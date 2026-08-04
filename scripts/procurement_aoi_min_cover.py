from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from concurrent.futures import Executor, Future
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

from PIL import Image, ImageDraw
from shapely import make_valid
from shapely.affinity import rotate as rotate_geometry
from shapely.affinity import scale as scale_geometry
from shapely.geometry import (
    GeometryCollection,
    LineString,
    MultiLineString,
    MultiPoint,
    MultiPolygon,
    Point,
    Polygon,
    box,
)
from shapely.geometry.base import BaseGeometry
from shapely.geometry.polygon import orient
from shapely.ops import nearest_points, unary_union


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "src"
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

from vector_rule_tool.engine import (  # noqa: E402
    _LocalProjector,
    _clean_short_edges,
    _regularized_cover,
    _tight_resampled_candidates,
)
from vector_rule_tool.models import (  # noqa: E402
    FieldSpec,
    RuleConfig,
    VectorDataset,
    VectorFeature,
)
from vector_rule_tool.vector_io import read_vector, write_vector  # noqa: E402


@dataclass(frozen=True)
class ConstraintConfig:
    min_edge_m: float = 5_000.0
    min_width_m: float = 5_000.0
    min_area_m2: float = 25_000_000.0
    min_interior_angle_deg: float = 60.0
    minimum_vertices: int = 4
    minimum_effective_corners: int = 4
    effective_turn_deg: float = 5.0
    coverage_tolerance_m: float = 0.02
    coverage_guard_m: float = 5.0
    design_distance_margin_m: float = 0.20
    design_area_margin_m2: float = 100.0
    design_angle_margin_deg: float = 0.01
    local_search_passes: int = 3

    @property
    def design_edge_m(self) -> float:
        return (
            self.min_edge_m + self.design_distance_margin_m
            if self.min_edge_m > 0
            else 0.0
        )

    @property
    def design_width_m(self) -> float:
        return (
            self.min_width_m + self.design_distance_margin_m
            if self.min_width_m > 0
            else 0.0
        )

    @property
    def candidate_scale_m(self) -> float:
        """Positive search scale without introducing an implicit constraint."""
        area_scale = (
            math.sqrt(self.design_area_m2) / 4.0
            if self.design_area_m2 > 0
            else 0.0
        )
        return max(
            self.design_edge_m,
            self.design_width_m,
            area_scale,
            100.0,
        )

    @property
    def design_area_m2(self) -> float:
        return self.min_area_m2 + self.design_area_margin_m2

    @property
    def design_angle_deg(self) -> float:
        return self.min_interior_angle_deg + self.design_angle_margin_deg


@dataclass
class CandidateMetrics:
    area_m2: float
    minimum_edge_m: float
    maximum_edge_m: float
    minimum_width_m: float
    minimum_interior_angle_deg: float
    vertex_count: int
    effective_corner_count: int


@dataclass
class WorkGroup:
    source: BaseGeometry
    source_original: BaseGeometry
    projector: _LocalProjector
    source_indices: list[int]
    source_labels: list[str]
    properties: dict[str, object]
    polygon: Polygon | None = None
    method: str = ""
    metrics: CandidateMetrics | None = None
    candidate_count: int = 0


@dataclass
class SearchStats:
    generated: int = 0
    covering: int = 0
    repaired: int = 0
    feasible: int = 0
    methods: dict[str, int] = field(default_factory=dict)

    def record(self, method: str) -> None:
        self.methods[method] = self.methods.get(method, 0) + 1


def _polygon_parts(geometry: BaseGeometry) -> list[Polygon]:
    if geometry.is_empty:
        return []
    repaired = make_valid(geometry) if not geometry.is_valid else geometry
    if isinstance(repaired, Polygon):
        return [Polygon(repaired.exterior)]
    if isinstance(repaired, MultiPolygon):
        return [Polygon(part.exterior) for part in repaired.geoms]
    if isinstance(repaired, GeometryCollection):
        parts: list[Polygon] = []
        for item in repaired.geoms:
            parts.extend(_polygon_parts(item))
        return parts
    return []


def _coverage_parts(geometry: BaseGeometry) -> list[BaseGeometry]:
    """Split supported input geometry while preserving points and lines."""
    if geometry.is_empty:
        return []
    repaired = make_valid(geometry) if not geometry.is_valid else geometry
    if isinstance(repaired, Polygon):
        return [Polygon(repaired.exterior)]
    if isinstance(repaired, MultiPolygon):
        return [Polygon(part.exterior) for part in repaired.geoms]
    if isinstance(repaired, Point):
        return [repaired]
    if isinstance(repaired, MultiPoint):
        return list(repaired.geoms)
    if isinstance(repaired, LineString):
        return [repaired]
    if isinstance(repaired, MultiLineString):
        return list(repaired.geoms)
    if isinstance(repaired, GeometryCollection):
        parts: list[BaseGeometry] = []
        for item in repaired.geoms:
            parts.extend(_coverage_parts(item))
        return parts
    return []


def _single_polygon(geometry: BaseGeometry) -> Polygon | None:
    if geometry.is_empty:
        return None
    repaired = make_valid(geometry) if not geometry.is_valid else geometry
    if isinstance(repaired, Polygon):
        return _normalize_polygon_ring(Polygon(repaired.exterior))
    if isinstance(repaired, MultiPolygon):
        merged = unary_union([Polygon(part.exterior) for part in repaired.geoms])
        if isinstance(merged, Polygon):
            return _normalize_polygon_ring(Polygon(merged.exterior))
    if isinstance(repaired, GeometryCollection):
        polygons = _polygon_parts(repaired)
        merged = unary_union(polygons)
        if isinstance(merged, Polygon):
            return _normalize_polygon_ring(Polygon(merged.exterior))
    return None


def _normalize_polygon_ring(polygon: Polygon) -> Polygon:
    points = list(polygon.exterior.coords)[:-1]
    if len(points) < 3:
        return orient(polygon, sign=1.0)
    deduplicated: list[tuple[float, float]] = []
    for point in points:
        if (
            not deduplicated
            or math.hypot(
                point[0] - deduplicated[-1][0],
                point[1] - deduplicated[-1][1],
            )
            > 1e-5
        ):
            deduplicated.append((point[0], point[1]))
    if (
        len(deduplicated) >= 2
        and math.hypot(
            deduplicated[0][0] - deduplicated[-1][0],
            deduplicated[0][1] - deduplicated[-1][1],
        )
        <= 1e-5
    ):
        deduplicated.pop()
    changed = True
    while changed and len(deduplicated) > 3:
        changed = False
        kept: list[tuple[float, float]] = []
        count = len(deduplicated)
        for index, point in enumerate(deduplicated):
            previous = deduplicated[index - 1]
            following = deduplicated[(index + 1) % count]
            first_x = point[0] - previous[0]
            first_y = point[1] - previous[1]
            second_x = following[0] - point[0]
            second_y = following[1] - point[1]
            first_length = math.hypot(first_x, first_y)
            second_length = math.hypot(second_x, second_y)
            cross = first_x * second_y - first_y * second_x
            dot = first_x * second_x + first_y * second_y
            collinear_forward = (
                first_length > 1e-9
                and second_length > 1e-9
                and abs(cross) <= first_length * second_length * 1e-10
                and dot > 0.0
            )
            if collinear_forward:
                changed = True
            else:
                kept.append(point)
        deduplicated = kept
    normalized = Polygon(deduplicated)
    return orient(normalized, sign=1.0)


def _edge_lengths(polygon: Polygon) -> list[float]:
    points = list(polygon.exterior.coords)[:-1]
    return [
        math.hypot(
            points[(index + 1) % len(points)][0] - point[0],
            points[(index + 1) % len(points)][1] - point[1],
        )
        for index, point in enumerate(points)
    ]


def _signed_turn_degrees(
    previous: tuple[float, float],
    point: tuple[float, float],
    following: tuple[float, float],
) -> float:
    incoming_x = point[0] - previous[0]
    incoming_y = point[1] - previous[1]
    outgoing_x = following[0] - point[0]
    outgoing_y = following[1] - point[1]
    cross = incoming_x * outgoing_y - incoming_y * outgoing_x
    dot = incoming_x * outgoing_x + incoming_y * outgoing_y
    return math.degrees(math.atan2(cross, dot))


def _interior_angles(polygon: Polygon) -> list[float]:
    polygon = orient(polygon, sign=1.0)
    points = list(polygon.exterior.coords)[:-1]
    result: list[float] = []
    for index, point in enumerate(points):
        turn = _signed_turn_degrees(
            points[index - 1],
            point,
            points[(index + 1) % len(points)],
        )
        interior = 180.0 - turn
        if interior <= 0.0:
            interior += 360.0
        result.append(interior)
    return result


def _effective_corner_count(polygon: Polygon, threshold_deg: float) -> int:
    polygon = orient(polygon, sign=1.0)
    points = list(polygon.exterior.coords)[:-1]
    return sum(
        abs(
            _signed_turn_degrees(
                points[index - 1],
                point,
                points[(index + 1) % len(points)],
            )
        )
        + 1e-9
        >= threshold_deg
        for index, point in enumerate(points)
    )


def _minimum_caliper_width(geometry: BaseGeometry) -> float:
    hull = geometry.convex_hull
    if not isinstance(hull, Polygon):
        return 0.0
    points = list(hull.exterior.coords)[:-1]
    if len(points) < 3:
        return 0.0
    minimum = math.inf
    for index, point in enumerate(points):
        following = points[(index + 1) % len(points)]
        dx = following[0] - point[0]
        dy = following[1] - point[1]
        length = math.hypot(dx, dy)
        if length <= 1e-9:
            continue
        normal_x = -dy / length
        normal_y = dx / length
        projections = [
            item[0] * normal_x + item[1] * normal_y
            for item in points
        ]
        minimum = min(minimum, max(projections) - min(projections))
    return 0.0 if not math.isfinite(minimum) else minimum


def _candidate_metrics(polygon: Polygon, config: ConstraintConfig) -> CandidateMetrics:
    edges = _edge_lengths(polygon)
    angles = _interior_angles(polygon)
    return CandidateMetrics(
        area_m2=polygon.area,
        minimum_edge_m=min(edges, default=0.0),
        maximum_edge_m=max(edges, default=0.0),
        minimum_width_m=_minimum_caliper_width(polygon),
        minimum_interior_angle_deg=min(angles, default=0.0),
        vertex_count=len(polygon.exterior.coords) - 1,
        effective_corner_count=_effective_corner_count(
            polygon,
            config.effective_turn_deg,
        ),
    )


def _covers(candidate: Polygon, source: BaseGeometry, tolerance_m: float) -> bool:
    if candidate.covers(source):
        return True
    return candidate.buffer(tolerance_m, join_style="mitre").covers(source)


def _qualifies(
    candidate: BaseGeometry,
    source: BaseGeometry,
    config: ConstraintConfig,
    *,
    design_margin: bool,
) -> tuple[bool, CandidateMetrics | None]:
    if not isinstance(candidate, Polygon):
        return False, None
    if candidate.is_empty or not candidate.is_valid or candidate.interiors:
        return False, None
    metrics = _candidate_metrics(candidate, config)
    edge_limit = config.design_edge_m if design_margin else config.min_edge_m
    width_limit = config.design_width_m if design_margin else config.min_width_m
    area_limit = config.design_area_m2 if design_margin else config.min_area_m2
    angle_limit = (
        config.design_angle_deg
        if design_margin
        else config.min_interior_angle_deg
    )
    valid = (
        metrics.vertex_count >= config.minimum_vertices
        and metrics.effective_corner_count >= config.minimum_effective_corners
        and metrics.area_m2 + 0.01 >= area_limit
        and metrics.minimum_edge_m + 1e-7 >= edge_limit
        and metrics.minimum_width_m + 1e-7 >= width_limit
        and metrics.minimum_interior_angle_deg + 1e-7 >= angle_limit
        and _covers(candidate, source, config.coverage_tolerance_m)
    )
    return valid, metrics


def _rectangle_angles(source: BaseGeometry, step_degrees: float) -> list[float]:
    angles: set[float] = set()
    hull = source.convex_hull
    hull_edge_angles: dict[float, float] = {}
    if isinstance(hull, Polygon):
        points = list(hull.exterior.coords)[:-1]
        for index, point in enumerate(points):
            following = points[(index + 1) % len(points)]
            angle = math.degrees(
                math.atan2(following[1] - point[1], following[0] - point[0])
            )
            normalized = round(angle % 90.0, 9)
            length = math.hypot(
                following[0] - point[0],
                following[1] - point[1],
            )
            hull_edge_angles[normalized] = max(
                length,
                hull_edge_angles.get(normalized, 0.0),
            )
    maximum_hull_angles = (
        12
        if step_degrees >= 5.0
        else 24
        if step_degrees >= 2.0
        else 48
    )
    longest_angles = sorted(
        hull_edge_angles,
        key=hull_edge_angles.get,
        reverse=True,
    )[:maximum_hull_angles]
    angles.update(longest_angles)

    minimum_rectangle = source.minimum_rotated_rectangle
    if isinstance(minimum_rectangle, Polygon):
        rectangle_points = list(minimum_rectangle.exterior.coords)[:-1]
        for index, point in enumerate(rectangle_points):
            following = rectangle_points[(index + 1) % len(rectangle_points)]
            angle = math.degrees(
                math.atan2(
                    following[1] - point[1],
                    following[0] - point[0],
                )
            )
            angles.add(round(angle % 90.0, 9))
    count = max(1, math.ceil(90.0 / step_degrees))
    for index in range(count):
        angles.add(round(index * 90.0 / count, 9))
    return sorted(angles)


def _covering_rectangle(
    source: BaseGeometry,
    angle_degrees: float,
    config: ConstraintConfig,
    *,
    hull_points: Sequence[tuple[float, float]] | None = None,
) -> Polygon:
    angle = math.radians(angle_degrees)
    unit_x = (math.cos(angle), math.sin(angle))
    unit_y = (-unit_x[1], unit_x[0])
    if hull_points is None:
        hull = source.convex_hull
        if isinstance(hull, Polygon):
            points = list(hull.exterior.coords)[:-1]
        else:
            points = [(source.centroid.x, source.centroid.y)]
    else:
        points = list(hull_points)
    projected_x = [point[0] * unit_x[0] + point[1] * unit_x[1] for point in points]
    projected_y = [point[0] * unit_y[0] + point[1] * unit_y[1] for point in points]
    pad = config.coverage_tolerance_m
    minimum_x = min(projected_x) - pad
    maximum_x = max(projected_x) + pad
    minimum_y = min(projected_y) - pad
    maximum_y = max(projected_y) + pad
    width = max(maximum_x - minimum_x, config.design_edge_m, config.design_width_m)
    height = max(maximum_y - minimum_y, config.design_edge_m, config.design_width_m)
    if width * height < config.design_area_m2:
        square_side = math.sqrt(config.design_area_m2)
        if width <= square_side and height <= square_side:
            # Among all rectangles with the same required area, a square has
            # the shortest possible maximum edge and the lowest aspect ratio.
            # This prevents a tiny source from becoming a compliant but
            # commercially unreasonable 5 km x 60 km strip at 300 km2.
            width = square_side
            height = square_side
        elif width > square_side:
            # The source itself forces the long X dimension.  Keep its extent
            # and add only the Y dimension required for the area floor; a hard
            # aspect-ratio cap here would increase procurement area.
            height = max(height, config.design_area_m2 / width)
        else:
            width = max(width, config.design_area_m2 / height)
    centre_x = (minimum_x + maximum_x) / 2.0
    centre_y = (minimum_y + maximum_y) / 2.0
    # If a dimension was enlarged, keep the original projected extent centred.
    projected = [
        (centre_x - width / 2.0, centre_y - height / 2.0),
        (centre_x + width / 2.0, centre_y - height / 2.0),
        (centre_x + width / 2.0, centre_y + height / 2.0),
        (centre_x - width / 2.0, centre_y + height / 2.0),
    ]
    points_xy = [
        (
            item_x * unit_x[0] + item_y * unit_y[0],
            item_x * unit_x[1] + item_y * unit_y[1],
        )
        for item_x, item_y in projected
    ]
    return orient(Polygon(points_xy), sign=1.0)


def _best_rectangle(
    source: BaseGeometry,
    config: ConstraintConfig,
    *,
    step_degrees: float,
) -> tuple[Polygon, CandidateMetrics]:
    accepted: list[tuple[Polygon, CandidateMetrics]] = []
    hull = source.convex_hull
    hull_points = (
        list(hull.exterior.coords)[:-1]
        if isinstance(hull, Polygon)
        else [(source.centroid.x, source.centroid.y)]
    )
    for angle in _rectangle_angles(source, step_degrees):
        candidate = _covering_rectangle(
            source,
            angle,
            config,
            hull_points=hull_points,
        )
        valid, metrics = _qualifies(
            candidate,
            source,
            config,
            design_margin=True,
        )
        if valid and metrics is not None:
            accepted.append((candidate, metrics))
    if not accepted:
        raise RuntimeError("Unable to create a compliant covering rectangle")
    return min(
        accepted,
        key=lambda item: (
            item[1].area_m2,
            item[1].maximum_edge_m,
        ),
    )


def _violation_penalty(
    candidate: Polygon,
    config: ConstraintConfig,
) -> float:
    # Vertex repair calls this function thousands of times.  The former
    # implementation built the full candidate metrics (including the costly
    # caliper width) and then recomputed edges and angles, although the penalty
    # only uses edges, angles and the effective-corner count.
    edges = _edge_lengths(candidate)
    angles = _interior_angles(candidate)
    effective_corner_count = _effective_corner_count(
        candidate,
        config.effective_turn_deg,
    )
    return _violation_penalty_from_measurements(
        edges,
        angles,
        effective_corner_count,
        config,
    )


def _violation_penalty_from_measurements(
    edges: Sequence[float],
    angles: Sequence[float],
    effective_corner_count: int,
    config: ConstraintConfig,
) -> float:
    edge_penalty = (
        sum(
            (
                max(0.0, config.design_edge_m - edge)
                / config.design_edge_m
            )
            ** 2
            for edge in edges
        )
        if config.design_edge_m > 0
        else 0.0
    )
    angle_penalty = sum(
        (
            max(0.0, config.design_angle_deg - angle)
            / config.design_angle_deg
        )
        ** 2
        for angle in angles
    )
    corner_penalty = max(
        0,
        config.minimum_effective_corners - effective_corner_count,
    )
    return edge_penalty + angle_penalty + corner_penalty


def _remove_vertex(points: Sequence[tuple[float, float]], index: int) -> Polygon | None:
    if len(points) <= 4:
        return None
    trial_points = list(points)
    del trial_points[index]
    candidate = Polygon(trial_points)
    if candidate.is_empty or not candidate.is_valid:
        return None
    return orient(candidate, sign=1.0)


def _repair_by_vertex_removal(
    candidate: Polygon,
    source: BaseGeometry,
    config: ConstraintConfig,
) -> Polygon | None:
    current = orient(candidate, sign=1.0)
    maximum_rounds = max(12, 3 * (len(current.exterior.coords) - 1))
    for _ in range(maximum_rounds):
        points = list(current.exterior.coords)[:-1]
        if len(points) < config.minimum_vertices:
            return None
        edges = _edge_lengths(current)
        angles = _interior_angles(current)
        current_penalty = _violation_penalty(current, config)
        if current_penalty <= 1e-14:
            return current
        target_indices: set[int] = set()
        for index, edge in enumerate(edges):
            if edge + 1e-7 < config.design_edge_m:
                target_indices.add(index)
                target_indices.add((index + 1) % len(points))
        for index, angle in enumerate(angles):
            if angle + 1e-7 < config.design_angle_deg:
                target_indices.add(index)
        turns = [
            abs(
                _signed_turn_degrees(
                    points[index - 1],
                    point,
                    points[(index + 1) % len(points)],
                )
            )
            for index, point in enumerate(points)
        ]
        for index, turn in enumerate(turns):
            if turn < 1.0:
                target_indices.add(index)
        options: list[tuple[float, float, Polygon]] = []
        for index in target_indices:
            trial = _remove_vertex(points, index)
            if trial is None:
                continue
            if not _covers(trial, source, config.coverage_tolerance_m):
                continue
            penalty = _violation_penalty(trial, config)
            if penalty < current_penalty - 1e-12:
                options.append((penalty, trial.area, trial))
        if not options:
            return None
        current = min(options, key=lambda item: (item[0], item[1]))[2]
    return None


def _bounded_repair_candidate(
    candidate: Polygon,
    source: BaseGeometry,
    config: ConstraintConfig,
    *,
    maximum_vertices: int = 80,
) -> Polygon | None:
    """Bound the quadratic vertex-removal stage on dense source outlines."""
    if len(candidate.exterior.coords) - 1 <= maximum_vertices:
        return candidate
    tolerances = (
        config.candidate_scale_m * factor
        for factor in (0.03, 0.05, 0.08, 0.12, 0.18, 0.25, 0.35, 0.50)
    )
    best: Polygon | None = None
    best_vertices = math.inf
    for tolerance in tolerances:
        simplified = _single_polygon(
            candidate.simplify(tolerance, preserve_topology=True)
        )
        if simplified is None:
            continue
        vertex_count = len(simplified.exterior.coords) - 1
        if vertex_count >= best_vertices:
            continue
        if not _covers(simplified, source, config.coverage_tolerance_m):
            continue
        best = simplified
        best_vertices = vertex_count
        if vertex_count <= maximum_vertices:
            return simplified
    return best if best_vertices <= maximum_vertices else None


def _greedy_remove_redundant_vertices(
    candidate: Polygon,
    source: BaseGeometry,
    config: ConstraintConfig,
) -> Polygon:
    current = candidate
    while True:
        points = list(current.exterior.coords)[:-1]
        options: list[tuple[float, Polygon]] = []
        for index in range(len(points)):
            trial = _remove_vertex(points, index)
            if trial is None or trial.area >= current.area - 1.0:
                continue
            valid, _ = _qualifies(
                trial,
                source,
                config,
                design_margin=True,
            )
            if valid:
                options.append((trial.area, trial))
        if not options:
            return current
        current = min(options, key=lambda item: item[0])[1]


def _replace_vertex(
    points: Sequence[tuple[float, float]],
    index: int,
    replacement: tuple[float, float],
) -> Polygon | None:
    trial_points = list(points)
    trial_points[index] = replacement
    candidate = Polygon(trial_points)
    if candidate.is_empty or not candidate.is_valid:
        return None
    return orient(candidate, sign=1.0)


def _coordinate_shrink(
    candidate: Polygon,
    source: BaseGeometry,
    config: ConstraintConfig,
) -> Polygon:
    current = candidate
    fractions = (0.10, 0.25, 0.50, 0.75, 1.0)
    for _ in range(max(0, config.local_search_passes)):
        pass_start_area = current.area
        points = list(current.exterior.coords)[:-1]
        for index, point in enumerate(points):
            current_points = list(current.exterior.coords)[:-1]
            point = current_points[index]
            nearest = nearest_points(Point(point), source.boundary)[1]
            previous = current_points[index - 1]
            following = current_points[(index + 1) % len(current_points)]
            midpoint = (
                (previous[0] + following[0]) / 2.0,
                (previous[1] + following[1]) / 2.0,
            )
            centroid = current.centroid
            targets = (
                (nearest.x, nearest.y),
                midpoint,
                (centroid.x, centroid.y),
            )
            options: list[tuple[float, Polygon]] = []
            for target in targets:
                for fraction in fractions:
                    replacement = (
                        point[0] + (target[0] - point[0]) * fraction,
                        point[1] + (target[1] - point[1]) * fraction,
                    )
                    trial = _replace_vertex(current_points, index, replacement)
                    if trial is None or trial.area >= current.area - 1.0:
                        continue
                    valid, _ = _qualifies(
                        trial,
                        source,
                        config,
                        design_margin=True,
                    )
                    if valid:
                        options.append((trial.area, trial))
            if options:
                current = min(options, key=lambda item: item[0])[1]
        current = _greedy_remove_redundant_vertices(current, source, config)
        if current.area >= pass_start_area - 100.0:
            break
    return current


def _uniform_scale_shrink(
    candidate: Polygon,
    source: BaseGeometry,
    config: ConstraintConfig,
) -> Polygon:
    current = candidate
    centre = current.centroid
    # Small steps retain a feasible candidate close to the limiting boundary.
    for factor in (0.999, 0.9975, 0.995, 0.99, 0.98, 0.96, 0.93, 0.90):
        trial = scale_geometry(
            current,
            xfact=factor,
            yfact=factor,
            origin=(centre.x, centre.y),
        )
        valid, _ = _qualifies(
            trial,
            source,
            config,
            design_margin=True,
        )
        if valid and trial.area < current.area:
            current = orient(trial, sign=1.0)
    return current


def _vertex_count(geometry: BaseGeometry) -> int:
    if isinstance(geometry, Polygon):
        return len(geometry.exterior.coords) - 1
    if isinstance(geometry, MultiPolygon):
        return sum(
            len(part.exterior.coords) - 1
            for part in geometry.geoms
        )
    if isinstance(geometry, LineString):
        return len(geometry.coords)
    if isinstance(geometry, MultiLineString):
        return sum(len(part.coords) for part in geometry.geoms)
    return 1


def _bounded_search_source(
    source: BaseGeometry,
    config: ConstraintConfig,
    *,
    maximum_vertices: int = 1_600,
) -> BaseGeometry:
    """Return a lightweight outer proxy for dense candidate generation.

    The proxy is used only to manufacture candidates.  Every candidate is
    still checked and locally shrunk against ``source`` itself, so reducing
    search complexity cannot create an uncovered output.
    """
    if not isinstance(source, (Polygon, MultiPolygon)) or _vertex_count(source) <= maximum_vertices:
        return source

    scale = config.candidate_scale_m
    tolerances = tuple(
        max(1.0, scale * factor)
        for factor in (0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064)
    )
    for tolerance in tolerances:
        simplified = source.simplify(
            tolerance,
            preserve_topology=True,
        )
        if simplified.is_empty or not isinstance(
            simplified,
            (Polygon, MultiPolygon),
        ):
            continue
        if _vertex_count(simplified) > maximum_vertices:
            continue
        for margin_factor in (1.001, 1.05, 1.15, 1.35):
            proxy = simplified.buffer(
                tolerance * margin_factor + config.coverage_tolerance_m,
                quad_segs=1,
                join_style="mitre",
                mitre_limit=2.0,
            )
            if proxy.is_empty or not isinstance(
                proxy,
                (Polygon, MultiPolygon),
            ):
                continue
            if _vertex_count(proxy) > maximum_vertices:
                continue
            if _covers(proxy, source, config.coverage_tolerance_m):
                return proxy
    return source


def _minimum_requirement_buffer(
    source: BaseGeometry,
    config: ConstraintConfig,
) -> Polygon | None:
    """Find a near-minimum round buffer meeting the area and width floors.

    The former implementation always performed 48 binary-search buffers after
    as many as 40 growth buffers.  Dense municipal boundaries made each buffer
    expensive and the sub-millimetre margin precision had no procurement
    benefit.  An analytic area estimate plus an adaptive metre-scale stopping
    rule preserves a feasible high-side result with far fewer operations.
    """
    source_width = _minimum_caliper_width(source)
    width_margin = max(
        0.0,
        (config.design_width_m - source_width) / 2.0,
    )

    if (
        isinstance(source, Polygon)
        and source.area >= config.design_area_m2
        and source_width >= config.design_width_m
    ):
        return _single_polygon(
            source.buffer(
                config.coverage_tolerance_m,
                quad_segs=1,
                join_style="round",
            )
        )

    missing_area = max(0.0, config.design_area_m2 - source.area)
    if isinstance(source, Polygon):
        linear_coefficient = source.length
    elif isinstance(source, LineString):
        linear_coefficient = 2.0 * source.length
    else:
        linear_coefficient = 0.0
    if missing_area > 0:
        discriminant = (
            linear_coefficient * linear_coefficient
            + 4.0 * math.pi * missing_area
        )
        area_margin = (
            math.sqrt(discriminant) - linear_coefficient
        ) / (2.0 * math.pi)
    else:
        area_margin = 0.0

    low = 0.0
    high = max(1.0, width_margin, area_margin)

    def buffered(margin: float) -> Polygon | None:
        return _single_polygon(
            source.buffer(
                margin,
                quad_segs=4,
                join_style="round",
            )
        )

    trial = buffered(high)
    for _ in range(20):
        if (
            trial is not None
            and trial.area >= config.design_area_m2
            and _minimum_caliper_width(trial) >= config.design_width_m
        ):
            break
        low = high
        high = high * 1.6 + 1.0
        trial = buffered(high)
    else:
        return None

    precision_m = 0.25
    maximum_rounds = min(
        24,
        max(1, math.ceil(math.log2(max(1.0, (high - low) / precision_m))) + 1),
    )
    for _ in range(maximum_rounds):
        if high - low <= precision_m:
            break
        middle = (low + high) / 2.0
        middle_trial = buffered(middle)
        if (
            middle_trial is not None
            and middle_trial.area >= config.design_area_m2
            and _minimum_caliper_width(middle_trial) >= config.design_width_m
        ):
            high = middle
            trial = middle_trial
        else:
            low = middle
    return buffered(high + config.coverage_tolerance_m)


def _simplified_outer_candidates(
    source: BaseGeometry,
    config: ConstraintConfig,
    *,
    search_level: str,
) -> Iterable[tuple[str, Polygon]]:
    edge = config.candidate_scale_m
    if search_level == "fast":
        tolerance_factors = (0.55, 0.85, 1.20)
        margin_factors = (0.05, 0.15, 0.35, 0.65)
    elif search_level == "deep":
        tolerance_factors = (0.35, 0.50, 0.65, 0.80, 1.0, 1.25, 1.55, 2.0)
        margin_factors = (0.01, 0.025, 0.05, 0.10, 0.18, 0.30, 0.45, 0.65, 0.90)
    else:
        tolerance_factors = (0.45, 0.65, 0.85, 1.10, 1.40, 1.80)
        margin_factors = (0.025, 0.06, 0.12, 0.22, 0.38, 0.60, 0.85)

    source_width = _minimum_caliper_width(source)
    width_margin = max(0.0, (config.design_width_m - source_width) / 2.0)
    base = _minimum_requirement_buffer(source, config)
    if base is not None:
        yield ("minimum-requirement-buffer", base)
        resampled = _tight_resampled_candidates(
            base,
            source,
            config.candidate_scale_m,
        )
        resample_limit = 24 if search_level in {"fast", "balanced"} else 48
        for index, candidate in enumerate(
            sorted(resampled, key=lambda item: item.area)[:resample_limit],
            start=1,
        ):
            yield (f"boundary-resample-{index}", candidate)

    for tolerance_factor in tolerance_factors:
        tolerance = edge * tolerance_factor
        margins = {
            width_margin,
            *(tolerance * factor for factor in margin_factors),
        }
        for margin in sorted(margins):
            for join_style, join_name in (("bevel", "bevel"), ("mitre", "mitre")):
                raw = source.buffer(
                    margin,
                    quad_segs=1,
                    join_style=join_style,
                    mitre_limit=2.0,
                )
                raw = raw.simplify(
                    tolerance,
                    preserve_topology=True,
                )
                candidate = _single_polygon(raw)
                if candidate is None:
                    continue
                yield (
                    f"outer-{join_name}-t{tolerance_factor:.2f}-m{margin / edge:.3f}",
                    candidate,
                )


def _grid_angles(source: BaseGeometry, search_level: str) -> list[float]:
    step = 10.0 if search_level == "fast" else 5.0 if search_level == "balanced" else 2.5
    angles = {
        round(index * step, 9)
        for index in range(max(1, math.ceil(90.0 / step)))
    }
    rectangle = source.minimum_rotated_rectangle
    if isinstance(rectangle, Polygon):
        points = list(rectangle.exterior.coords)[:-1]
        if len(points) >= 2:
            angle = math.degrees(
                math.atan2(
                    points[1][1] - points[0][1],
                    points[1][0] - points[0][0],
                )
            )
            angles.add(round(angle % 90.0, 9))
    return sorted(angles)


def _phase_origins(minimum: float, maximum: float, cell_m: float) -> list[float]:
    span = maximum - minimum
    count = max(1, math.ceil(span / cell_m - 1e-12))
    low = maximum - count * cell_m
    high = minimum
    return sorted(
        {
            round(low, 8),
            round((low + high) / 2.0, 8),
            round(high, 8),
        }
    )


def _grid_cover_candidates(
    source: BaseGeometry,
    config: ConstraintConfig,
    *,
    search_level: str,
) -> Iterable[tuple[str, Polygon]]:
    cell_m = max(
        config.design_edge_m,
        config.design_width_m,
        math.sqrt(config.design_area_m2),
    )
    for angle in _grid_angles(source, search_level):
        rotated_source = rotate_geometry(
            source,
            -angle,
            origin=(0.0, 0.0),
            use_radians=False,
        )
        minimum_x, minimum_y, maximum_x, maximum_y = rotated_source.bounds
        origins_x = _phase_origins(minimum_x, maximum_x, cell_m)
        origins_y = _phase_origins(minimum_y, maximum_y, cell_m)
        for phase_x, origin_x in enumerate(origins_x):
            for phase_y, origin_y in enumerate(origins_y):
                start_x = math.floor((minimum_x - origin_x) / cell_m)
                end_x = math.ceil((maximum_x - origin_x) / cell_m)
                start_y = math.floor((minimum_y - origin_y) / cell_m)
                end_y = math.ceil((maximum_y - origin_y) / cell_m)
                cells: list[Polygon] = []
                for column in range(start_x, end_x):
                    left = origin_x + column * cell_m
                    right = left + cell_m
                    for row in range(start_y, end_y):
                        bottom = origin_y + row * cell_m
                        top = bottom + cell_m
                        cell = box(left, bottom, right, top)
                        intersection = cell.intersection(rotated_source)
                        if not intersection.is_empty and intersection.area > 1e-5:
                            cells.append(cell)
                if not cells:
                    continue
                tiled = _single_polygon(unary_union(cells))
                if tiled is None:
                    continue
                candidate = rotate_geometry(
                    tiled,
                    angle,
                    origin=(0.0, 0.0),
                    use_radians=False,
                )
                candidate = orient(candidate, sign=1.0)
                yield (
                    f"rotated-5km-grid-a{angle:.1f}-p{phase_x}{phase_y}",
                    candidate,
                )


def _equal_edge_seed_candidates(
    source: BaseGeometry,
    config: ConstraintConfig,
    *,
    search_level: str,
) -> Iterable[tuple[str, Polygon]]:
    if config.min_edge_m <= 0:
        return
    rule = RuleConfig(
        min_side_km=config.min_edge_m / 1_000.0,
        min_area_km2=config.min_area_m2 / 1_000_000.0,
        merge_nearby=False,
        deep_optimize=False,
        cover_search_level=0 if search_level in {"fast", "balanced"} else 1,
    )
    try:
        baseline_geometry = _regularized_cover(
            source,
            rule,
            force_single=True,
            extra_m=0.0,
        )
    except Exception:
        return
    baseline = _single_polygon(baseline_geometry)
    if baseline is None:
        return
    baseline_metrics = _candidate_metrics(baseline, config)
    width_margin = max(
        0.0,
        (config.design_width_m - baseline_metrics.minimum_width_m) / 2.0,
    )
    if (
        baseline_metrics.minimum_interior_angle_deg
        >= config.design_angle_deg
    ):
        margins = (max(0.25, width_margin + 0.25),)
        joins = ("mitre",)
        tolerances = (0.0,)
    else:
        factors = (
            (0.10, 0.25, 0.50, 0.75)
            if search_level == "fast"
            else (0.05, 0.10, 0.20, 0.30, 0.50, 0.75, 1.0)
        )
        margins = tuple(
            sorted(
                {
                    max(width_margin + 0.25, config.min_edge_m * factor)
                    for factor in factors
                }
            )
        )
        joins = ("bevel", "mitre")
        tolerances = (
            (0.0, config.min_edge_m * 0.25)
            if search_level == "fast"
            else (0.0, config.min_edge_m * 0.15, config.min_edge_m * 0.35)
        )
    for margin in margins:
        for join_style in joins:
            for tolerance in tolerances:
                candidate = baseline.buffer(
                    margin,
                    quad_segs=1,
                    join_style=join_style,
                    mitre_limit=2.0,
                )
                if tolerance > 0:
                    candidate = candidate.simplify(
                        tolerance,
                        preserve_topology=True,
                    )
                polygon = _single_polygon(candidate)
                if polygon is None:
                    continue
                yield (
                    "equal-edge-seed"
                    f"-{join_style}-m{margin / config.min_edge_m:.2f}"
                    f"-t{tolerance / config.min_edge_m:.2f}",
                    polygon,
                )


def _candidate_key(candidate: Polygon) -> tuple[tuple[int, int], ...]:
    return tuple(
        (round(point[0] * 10), round(point[1] * 10))
        for point in list(candidate.exterior.coords)[:-1]
    )


def _materialize_equal_edge_seed_candidates(
    payload: tuple[BaseGeometry, ConstraintConfig, str],
) -> list[tuple[str, Polygon]]:
    source, config, search_level = payload
    return list(
        _equal_edge_seed_candidates(
            source,
            config,
            search_level=search_level,
        )
    )


def _materialize_outer_candidates(
    payload: tuple[BaseGeometry, ConstraintConfig, str],
) -> list[tuple[str, Polygon]]:
    source, config, search_level = payload
    return list(
        _simplified_outer_candidates(
            source,
            config,
            search_level=search_level,
        )
    )


def optimize_cover(
    source: BaseGeometry,
    config: ConstraintConfig,
    *,
    search_level: str,
    lightweight: bool = False,
    candidate_executor: Executor | None = None,
) -> tuple[Polygon, CandidateMetrics, str, SearchStats]:
    stats = SearchStats()
    search_source = _bounded_search_source(source, config)
    rectangle_step = 5.0 if search_level == "fast" else 2.0 if search_level == "balanced" else 1.0
    rectangle, rectangle_metrics = _best_rectangle(
        source,
        config,
        step_degrees=rectangle_step,
    )
    best = rectangle
    best_metrics = rectangle_metrics
    best_method = "oriented-rectangle-fallback"
    stats.generated += 1
    stats.covering += 1
    stats.feasible += 1
    stats.record(best_method)

    # If the covering rectangle already reaches the joint theoretical floor
    # imposed by source area, minimum area, minimum edge and minimum width,
    # no other feasible polygon can reduce its area.  Returning here is exact,
    # not a heuristic, and is especially important for many tiny fragments and
    # point-to-square conversion.
    lower_bound = max(
        source.area,
        config.design_area_m2,
        config.design_edge_m * config.design_width_m,
    )
    if best_metrics.area_m2 <= lower_bound + 1.0:
        return best, best_metrics, best_method, stats

    equal_edge_future: Future[list[tuple[str, Polygon]]] | None = None
    outer_future: Future[list[tuple[str, Polygon]]] | None = None
    if candidate_executor is not None and not lightweight:
        if (
            config.min_edge_m > 0
            and best_metrics.area_m2 > lower_bound * 1.12 + 1_000.0
        ):
            equal_edge_future = candidate_executor.submit(
                _materialize_equal_edge_seed_candidates,
                (search_source, config, search_level),
            )
        outer_future = candidate_executor.submit(
            _materialize_outer_candidates,
            (search_source, config, search_level),
        )

    seen: set[tuple[tuple[int, int], ...]] = {_candidate_key(rectangle)}
    for method, grid_candidate in _grid_cover_candidates(
        search_source,
        config,
        search_level=search_level,
    ):
        stats.generated += 1
        if grid_candidate.area >= best.area - 1.0:
            continue
        if not _covers(
            grid_candidate,
            source,
            config.coverage_tolerance_m,
        ):
            continue
        stats.covering += 1
        key = _candidate_key(grid_candidate)
        if key in seen:
            continue
        seen.add(key)
        valid, metrics = _qualifies(
            grid_candidate,
            source,
            config,
            design_margin=True,
        )
        if not valid or metrics is None:
            continue
        stats.feasible += 1
        stats.record(method)
        if metrics.area_m2 < best_metrics.area_m2 - 1.0:
            best = grid_candidate
            best_metrics = metrics
            best_method = method
            if best_metrics.area_m2 <= lower_bound + 1.0:
                return best, best_metrics, best_method, stats

    if (
        not lightweight
        and config.min_edge_m > 0
        and best_metrics.area_m2 > lower_bound * 1.12 + 1_000.0
    ):
        equal_edge_candidates = (
            equal_edge_future.result()
            if equal_edge_future is not None
            else _equal_edge_seed_candidates(
                search_source,
                config,
                search_level=search_level,
            )
        )
        for method, raw in equal_edge_candidates:
            stats.generated += 1
            if raw.area >= best.area * 1.20:
                continue
            if not _covers(raw, source, config.coverage_tolerance_m):
                continue
            stats.covering += 1
            try:
                cleaned = _clean_short_edges(
                    raw,
                    source,
                    config.design_edge_m,
                    allow_outward_intersections=True,
                )
                variant = _single_polygon(cleaned)
            except Exception:
                variant = raw
            if variant is None:
                continue
            bounded = _bounded_repair_candidate(variant, source, config)
            if bounded is None:
                continue
            repaired = _repair_by_vertex_removal(bounded, source, config)
            if repaired is None:
                continue
            stats.repaired += 1
            key = _candidate_key(repaired)
            if key in seen:
                continue
            seen.add(key)
            valid, metrics = _qualifies(
                repaired,
                source,
                config,
                design_margin=True,
            )
            if not valid or metrics is None:
                continue
            stats.feasible += 1
            stats.record(method)
            if metrics.area_m2 < best_metrics.area_m2 - 1.0:
                best = repaired
                best_metrics = metrics
                best_method = method
                if best_metrics.area_m2 <= lower_bound + 1.0:
                    return best, best_metrics, best_method, stats

    outer_candidates = ()
    if not lightweight:
        outer_candidates = (
            outer_future.result()
            if outer_future is not None
            else _simplified_outer_candidates(
                search_source,
                config,
                search_level=search_level,
            )
        )
    for method, raw in outer_candidates:
        stats.generated += 1
        if raw.area >= best.area * 1.20:
            continue
        if not _covers(raw, source, config.coverage_tolerance_m):
            continue
        stats.covering += 1
        cleaned_variants: list[tuple[str, Polygon]] = [(method, raw)]
        if config.design_edge_m > 0:
            try:
                cleaned = _clean_short_edges(
                    raw,
                    source,
                    config.design_edge_m,
                    allow_outward_intersections=True,
                )
                cleaned_polygon = _single_polygon(cleaned)
                if cleaned_polygon is not None:
                    cleaned_variants.append((f"{method}+edge-clean", cleaned_polygon))
            except Exception:
                pass
        for variant_method, variant in cleaned_variants:
            bounded = _bounded_repair_candidate(variant, source, config)
            if bounded is None:
                continue
            repaired = _repair_by_vertex_removal(bounded, source, config)
            if repaired is None:
                continue
            stats.repaired += 1
            key = _candidate_key(repaired)
            if key in seen:
                continue
            seen.add(key)
            valid, metrics = _qualifies(
                repaired,
                source,
                config,
                design_margin=True,
            )
            if not valid or metrics is None:
                continue
            stats.feasible += 1
            stats.record(variant_method)
            if metrics.area_m2 < best_metrics.area_m2 - 1.0:
                best = repaired
                best_metrics = metrics
                best_method = variant_method
                if best_metrics.area_m2 <= lower_bound + 1.0:
                    return best, best_metrics, best_method, stats

    best = _uniform_scale_shrink(best, source, config)
    best = _greedy_remove_redundant_vertices(best, source, config)
    best = _coordinate_shrink(best, source, config)
    valid, final_metrics = _qualifies(
        best,
        source,
        config,
        design_margin=True,
    )
    if not valid or final_metrics is None:
        raise RuntimeError("Internal optimizer error: final candidate is not compliant")
    if final_metrics.area_m2 < best_metrics.area_m2 - 1.0:
        best_method += "+local-shrink"
    return best, final_metrics, best_method, stats


def _build_initial_groups(
    dataset: VectorDataset,
) -> list[WorkGroup]:
    groups: list[WorkGroup] = []
    for feature_number, feature in enumerate(dataset.features, start=1):
        parts = _coverage_parts(feature.geometry)
        for part_number, part in enumerate(parts, start=1):
            label = (
                str(feature_number)
                if len(parts) == 1
                else f"{feature_number}.{part_number}"
            )
            projector = _LocalProjector(dataset.crs, part)
            metric_part = projector.to_metric(part)
            if isinstance(metric_part, Polygon):
                metric_part = orient(metric_part, sign=1.0)
            groups.append(
                WorkGroup(
                    source=metric_part,
                    source_original=(
                        orient(part, sign=1.0)
                        if isinstance(part, Polygon)
                        else part
                    ),
                    projector=projector,
                    source_indices=[feature_number],
                    source_labels=[label],
                    properties=dict(feature.properties),
                )
            )
    if not groups:
        raise ValueError("Input contains no processable point, line, or polygon")
    return groups


def _merge_adjacent_polygon_groups(
    groups: Sequence[WorkGroup],
    source_crs,
) -> list[WorkGroup]:
    """Collapse every touching/overlapping polygon component into one group.

    This is a procurement grouping rule, not an economic merge.  Therefore it
    deliberately ignores the optional nearby-merge switch, area-saving test,
    group-size cap, and fusion-round cap.  Point and line inputs retain their
    independent semantics and can still participate in the later optional
    nearby merge.
    """

    if len(groups) < 2:
        return list(groups)

    parent = list(range(len(groups)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(first: int, second: int) -> None:
        first_root = find(first)
        second_root = find(second)
        if first_root != second_root:
            parent[second_root] = first_root

    polygon_indices = [
        index
        for index, group in enumerate(groups)
        if isinstance(group.source_original, (Polygon, MultiPolygon))
    ]
    # Sweep on X bounds before the exact topology test.  This keeps dense SHP
    # datasets from paying an O(n^2) geometry-predicate cost while preserving
    # exact intersects/touches semantics (zero gap only).
    ordered = sorted(
        polygon_indices,
        key=lambda index: (
            groups[index].source_original.bounds[0],
            groups[index].source_original.bounds[1],
            index,
        ),
    )
    active: list[int] = []
    for current_index in ordered:
        current = groups[current_index].source_original
        current_min_x, current_min_y, _, current_max_y = current.bounds
        active = [
            candidate_index
            for candidate_index in active
            if groups[candidate_index].source_original.bounds[2]
            >= current_min_x
        ]
        for candidate_index in active:
            candidate = groups[candidate_index].source_original
            _, candidate_min_y, _, candidate_max_y = candidate.bounds
            if candidate_max_y < current_min_y or candidate_min_y > current_max_y:
                continue
            if candidate.intersects(current):
                union(candidate_index, current_index)
        active.append(current_index)

    members_by_root: dict[int, list[int]] = {}
    for index in range(len(groups)):
        members_by_root.setdefault(find(index), []).append(index)

    merged_groups: list[tuple[int, WorkGroup]] = []
    for member_indices in members_by_root.values():
        first_index = min(member_indices)
        if len(member_indices) == 1:
            merged_groups.append((first_index, groups[first_index]))
            continue

        members = [groups[index] for index in sorted(member_indices)]
        source_original = unary_union(
            [member.source_original for member in members]
        )
        projector = _LocalProjector(source_crs, source_original)
        source = unary_union(
            [
                projector.to_metric(member.source_original)
                for member in members
            ]
        )
        merged_groups.append(
            (
                first_index,
                WorkGroup(
                    source=source,
                    source_original=source_original,
                    projector=projector,
                    source_indices=sorted(
                        {
                            source_index
                            for member in members
                            for source_index in member.source_indices
                        }
                    ),
                    source_labels=[
                        source_label
                        for member in members
                        for source_label in member.source_labels
                    ],
                    properties=dict(members[0].properties),
                ),
            )
        )

    return [
        group
        for _, group in sorted(merged_groups, key=lambda item: item[0])
    ]


def _required_cover_source(
    source: BaseGeometry,
    config: ConstraintConfig,
) -> BaseGeometry:
    if config.coverage_guard_m <= 0 and isinstance(
        source,
        (Polygon, MultiPolygon),
    ):
        return source
    guard_m = max(config.coverage_guard_m, 0.01)
    return source.buffer(
        guard_m,
        quad_segs=1,
        cap_style="square",
        join_style="mitre",
    )


def _optimize_group(
    group: WorkGroup,
    config: ConstraintConfig,
    *,
    search_level: str,
    lightweight: bool = False,
    candidate_executor: Executor | None = None,
) -> WorkGroup:
    # Optimise against a deliberately enlarged source, rather than the source
    # boundary itself.  The metre-scale guard is negligible for procurement
    # area but prevents projection/write round-trips from producing a visible
    # or numerical sliver outside the delivered polygon.
    required_source = _required_cover_source(group.source, config)
    polygon, metrics, method, stats = optimize_cover(
        required_source,
        config,
        search_level=search_level,
        lightweight=lightweight,
        candidate_executor=candidate_executor,
    )
    group.polygon = polygon
    group.metrics = metrics
    group.method = method
    group.candidate_count = stats.generated
    return group


def _merge_overlapping_output_groups(
    groups: Sequence[WorkGroup],
    source_crs,
    config: ConstraintConfig,
    *,
    search_level: str,
    progress_hook: Callable[[float, int, str], None] | None = None,
) -> list[WorkGroup]:
    """Re-optimise intersecting normalized outputs as one mandatory group.

    Source adjacency alone is insufficient when a minimum-area expansion turns
    nearby tiny fragments into overlapping procurement polygons.  The overlap
    is therefore treated as a hard grouping rule: merge the original sources,
    discard the provisional output boundaries, and optimise one new polygon.
    Repeating to a fixed point handles an enlarged merged result that reaches a
    third output in the next round.
    """

    current_groups = list(groups)
    maximum_rounds = max(1, len(current_groups) - 1)
    round_number = 0
    while len(current_groups) > 1:
        round_number += 1
        output_original: list[Polygon] = []
        for group in current_groups:
            assert group.polygon is not None
            candidate = _single_polygon(
                group.projector.from_metric(group.polygon)
            )
            if candidate is None:
                raise RuntimeError(
                    "Normalized output is not a simple polygon before overlap grouping"
                )
            output_original.append(candidate)

        parent = list(range(len(current_groups)))

        def find(index: int) -> int:
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        def union(first: int, second: int) -> None:
            first_root = find(first)
            second_root = find(second)
            if first_root != second_root:
                parent[second_root] = first_root

        ordered = sorted(
            range(len(current_groups)),
            key=lambda index: (
                output_original[index].bounds[0],
                output_original[index].bounds[1],
                index,
            ),
        )
        active: list[int] = []
        for current_index in ordered:
            current = output_original[current_index]
            current_min_x, current_min_y, _, current_max_y = current.bounds
            active = [
                candidate_index
                for candidate_index in active
                if output_original[candidate_index].bounds[2]
                >= current_min_x
            ]
            for candidate_index in active:
                candidate = output_original[candidate_index]
                _, candidate_min_y, _, candidate_max_y = candidate.bounds
                if (
                    candidate_max_y < current_min_y
                    or candidate_min_y > current_max_y
                ):
                    continue
                if candidate.intersects(current):
                    union(candidate_index, current_index)
            active.append(current_index)

        components: dict[int, list[int]] = {}
        for index in range(len(current_groups)):
            components.setdefault(find(index), []).append(index)
        if all(len(indices) == 1 for indices in components.values()):
            return current_groups

        if progress_hook is not None:
            progress_hook(
                min(round_number - 1, maximum_rounds),
                maximum_rounds,
                (
                    f"输出相交强制融合第 {round_number} 轮："
                    f"{len(current_groups)} 个面归并为 {len(components)} 组"
                ),
            )

        next_groups: list[tuple[int, WorkGroup]] = []
        for member_indices in components.values():
            first_index = min(member_indices)
            if len(member_indices) == 1:
                next_groups.append(
                    (first_index, current_groups[first_index])
                )
                continue

            members = [
                current_groups[index]
                for index in sorted(member_indices)
            ]
            source_original = unary_union(
                [member.source_original for member in members]
            )
            projector = _LocalProjector(source_crs, source_original)
            merged = WorkGroup(
                source=unary_union(
                    [
                        projector.to_metric(member.source_original)
                        for member in members
                    ]
                ),
                source_original=source_original,
                projector=projector,
                source_indices=sorted(
                    {
                        source_index
                        for member in members
                        for source_index in member.source_indices
                    }
                ),
                source_labels=[
                    source_label
                    for member in members
                    for source_label in member.source_labels
                ],
                properties=dict(members[0].properties),
            )
            _optimize_group(
                merged,
                config,
                search_level=search_level,
            )
            merged.method = f"output-overlap-group+{merged.method}"
            next_groups.append((first_index, merged))

        current_groups = [
            group
            for _, group in sorted(next_groups, key=lambda item: item[0])
        ]
        if progress_hook is not None:
            progress_hook(
                min(round_number, maximum_rounds),
                maximum_rounds,
                (
                    f"输出相交强制融合第 {round_number} 轮完成："
                    f"剩余 {len(current_groups)} 个面"
                ),
            )

    return current_groups


def _merge_groups_if_economic(
    groups: list[WorkGroup],
    source_crs,
    config: ConstraintConfig,
    *,
    merge_distance_m: float,
    maximum_group_parts: int,
    search_level: str,
    progress_hook: Callable[[float, int, str], None] | None = None,
    merge_only_small: bool = False,
    maximum_rounds_limit: int = 0,
    maximum_candidates_per_round: int = 0,
) -> list[WorkGroup]:
    if merge_distance_m <= 0:
        return groups
    maximum_rounds = max(1, len(groups) - 1)
    if maximum_rounds_limit > 0:
        maximum_rounds = min(maximum_rounds, maximum_rounds_limit)
    round_number = 0
    while True:
        round_number += 1
        if round_number > maximum_rounds:
            return groups
        if progress_hook is not None:
            progress_hook(
                min(round_number - 1, maximum_rounds),
                maximum_rounds,
                f"经济融合第 {round_number} 轮：检查 {len(groups)} 个候选面",
            )
        # Project every group once for inexpensive conservative distance
        # screening.  The former pair loop reprojected and unioned the full
        # multi-thousand-node geometries before it knew whether a pair was
        # within the fusion distance, which dominated dense city datasets.
        screen_projector = _LocalProjector(
            source_crs,
            groups[0].source_original,
        )
        screen_tolerance = max(
            25.0,
            min(100.0, config.candidate_scale_m * 0.01),
        )
        screen_sources = [
            screen_projector.to_metric(group.source_original)
            for group in groups
        ]
        screen_simplified = [
            geometry.simplify(
                screen_tolerance,
                preserve_topology=True,
            )
            for geometry in screen_sources
        ]
        screen_limit = (
            merge_distance_m + 2.0 * screen_tolerance + 50.0
        )

        pair_tests: list[
            tuple[float, int, int, WorkGroup, float]
        ] = []
        for first_index, first in enumerate(groups):
            assert first.metrics is not None
            for second_index in range(first_index + 1, len(groups)):
                second = groups[second_index]
                assert second.metrics is not None
                if (
                    len(first.source_labels) + len(second.source_labels)
                    > maximum_group_parts
                ):
                    continue
                if (
                    merge_only_small
                    and first.source.area + 0.01 >= config.min_area_m2
                    and second.source.area + 0.01 >= config.min_area_m2
                ):
                    continue
                first_bounds = screen_sources[first_index].bounds
                second_bounds = screen_sources[second_index].bounds
                delta_x = max(
                    first_bounds[0] - second_bounds[2],
                    second_bounds[0] - first_bounds[2],
                    0.0,
                )
                delta_y = max(
                    first_bounds[1] - second_bounds[3],
                    second_bounds[1] - first_bounds[3],
                    0.0,
                )
                if math.hypot(delta_x, delta_y) > screen_limit:
                    continue
                if (
                    screen_simplified[first_index].distance(
                        screen_simplified[second_index]
                    )
                    > screen_limit
                ):
                    continue
                pair_original = unary_union(
                    [first.source_original, second.source_original]
                )
                pair_projector = _LocalProjector(source_crs, pair_original)
                first_in_pair = pair_projector.to_metric(first.source_original)
                second_in_pair = pair_projector.to_metric(second.source_original)
                if first_in_pair.distance(second_in_pair) > merge_distance_m:
                    continue
                source = unary_union([first_in_pair, second_in_pair])
                current_area = first.metrics.area_m2 + second.metrics.area_m2
                theoretical_floor = max(
                    config.design_area_m2,
                    config.design_edge_m * config.design_width_m,
                    source.area,
                )
                maximum_possible_saving = current_area - theoretical_floor
                if maximum_possible_saving <= 1_000.0:
                    continue
                merged = WorkGroup(
                    source=source,
                    source_original=pair_original,
                    projector=pair_projector,
                    source_indices=sorted(
                        set(first.source_indices + second.source_indices)
                    ),
                    source_labels=first.source_labels + second.source_labels,
                    properties=dict(first.properties),
                )
                pair_tests.append(
                    (
                        maximum_possible_saving,
                        first_index,
                        second_index,
                        merged,
                        current_area,
                    )
                )
        if not pair_tests:
            return groups
        if (
            maximum_candidates_per_round > 0
            and len(pair_tests) > maximum_candidates_per_round
        ):
            selected_indices = set(
                sorted(
                    range(len(pair_tests)),
                    key=lambda index: (-pair_tests[index][0], index),
                )[:maximum_candidates_per_round]
            )
            pair_tests = [
                item
                for index, item in enumerate(pair_tests)
                if index in selected_indices
            ]

        # Exact branch-and-bound in the original pair order.  Once the best
        # realised saving reaches every remaining pair's mathematical upper
        # bound, no later optimisation can change the selected merge.  This is
        # particularly effective for a 300 km2 floor, where many close pairs
        # immediately attain that floor.
        suffix_maximum = [0.0] * (len(pair_tests) + 1)
        for index in range(len(pair_tests) - 1, -1, -1):
            suffix_maximum[index] = max(
                pair_tests[index][0],
                suffix_maximum[index + 1],
            )
        best_option: tuple[float, int, int, WorkGroup] | None = None
        for index, (
            _maximum_possible_saving,
            first_index,
            second_index,
            merged,
            current_area,
        ) in enumerate(pair_tests):
            if progress_hook is not None:
                progress_hook(
                    (round_number - 1)
                    + (index + 1) / (len(pair_tests) + 1),
                    maximum_rounds,
                    (
                        f"经济融合第 {round_number} 轮："
                        f"试算 {index + 1}/{len(pair_tests)}"
                    ),
                )
            # Pair tests use the fast candidate search. The winning merge is
            # re-optimised at the requested level before acceptance.
            merged = _optimize_group(
                merged,
                config,
                search_level="fast",
                lightweight=True,
            )
            assert merged.metrics is not None
            saving = current_area - merged.metrics.area_m2
            if saving > 1_000.0 and (
                best_option is None or saving > best_option[0]
            ):
                best_option = (
                    saving,
                    first_index,
                    second_index,
                    merged,
                )
            if (
                best_option is not None
                and best_option[0] >= suffix_maximum[index + 1]
            ):
                break
        if best_option is None:
            return groups
        _, first_index, second_index, merged = best_option
        assert merged.metrics is not None
        required_merged_source = _required_cover_source(
            merged.source,
            config,
        )
        merged_lower_bound = max(
            required_merged_source.area,
            config.design_area_m2,
            config.design_edge_m * config.design_width_m,
        )
        if merged.metrics.area_m2 > merged_lower_bound + 1.0:
            merged = _optimize_group(
                merged,
                config,
                search_level=search_level,
            )
            assert merged.metrics is not None
        current_area = (
            groups[first_index].metrics.area_m2
            + groups[second_index].metrics.area_m2
        )
        if merged.metrics.area_m2 >= current_area - 1_000.0:
            # Mark this pair as uneconomic by stopping. With deterministic
            # candidates, repeating the same round cannot improve it.
            return groups
        print(
            f"[merge {round_number}] {groups[first_index].source_labels} + "
            f"{groups[second_index].source_labels}: "
            f"save {(current_area - merged.metrics.area_m2) / 1_000_000.0:.3f} km2",
            flush=True,
        )
        groups = [
            item
            for index, item in enumerate(groups)
            if index not in {first_index, second_index}
        ]
        groups.append(merged)
        groups.sort(key=lambda item: min(item.source_indices))
        if progress_hook is not None:
            progress_hook(
                min(round_number, maximum_rounds),
                maximum_rounds,
                f"经济融合第 {round_number} 轮完成：剩余 {len(groups)} 个面",
            )


def _add_fields(
    fields: Sequence[FieldSpec],
) -> list[FieldSpec]:
    result = list(fields)
    existing = {field.name.upper() for field in result}
    additions = (
        FieldSpec("MC_AREA", "N", 18, 6),
        FieldSpec("MC_ADDED", "N", 18, 6),
        FieldSpec("MC_EDGE", "N", 18, 6),
        FieldSpec("MC_WIDTH", "N", 18, 6),
        FieldSpec("MC_ANGLE", "N", 18, 3),
        FieldSpec("MC_VERT", "N", 10, 0),
        FieldSpec("MC_SRCS", "C", 254, 0),
        FieldSpec("MC_METHOD", "C", 80, 0),
    )
    for field_spec in additions:
        if field_spec.name.upper() not in existing:
            result.append(field_spec)
    return result


def _output_dataset(
    source_dataset: VectorDataset,
    groups: Sequence[WorkGroup],
) -> VectorDataset:
    features: list[VectorFeature] = []
    for index, group in enumerate(groups, start=1):
        assert group.polygon is not None
        assert group.metrics is not None
        properties = dict(group.properties)
        properties.update(
            {
                "MC_AREA": round(group.metrics.area_m2 / 1_000_000.0, 6),
                "MC_ADDED": round(
                    (group.metrics.area_m2 - group.source.area) / 1_000_000.0,
                    6,
                ),
                "MC_EDGE": round(group.metrics.minimum_edge_m / 1_000.0, 6),
                "MC_WIDTH": round(group.metrics.minimum_width_m / 1_000.0, 6),
                "MC_ANGLE": round(group.metrics.minimum_interior_angle_deg, 3),
                "MC_VERT": group.metrics.vertex_count,
                "MC_SRCS": ",".join(group.source_labels),
                "MC_METHOD": group.method,
            }
        )
        features.append(
            VectorFeature(
                geometry=group.projector.from_metric(group.polygon),
                properties=properties,
                source_index=index,
            )
        )
    return VectorDataset(
        source_path=source_dataset.source_path,
        source_format="shapefile",
        crs=source_dataset.crs,
        crs_text=source_dataset.crs_text,
        features=features,
        fields=_add_fields(source_dataset.fields),
        encoding="utf-8",
        geometry_kind="polygon",
    )


def _validate_written_output(
    output_path: Path,
    groups: Sequence[WorkGroup],
    config: ConstraintConfig,
) -> tuple[list[dict[str, object]], float]:
    written = read_vector(output_path)
    if len(written.features) != len(groups):
        raise RuntimeError(
            f"Written feature count changed: {len(groups)} -> {len(written.features)}"
        )
    rows: list[dict[str, object]] = []
    output_polygons: list[Polygon] = []
    for index, (feature, group) in enumerate(
        zip(written.features, groups),
        start=1,
    ):
        metric = group.projector.to_metric(feature.geometry)
        candidate = _single_polygon(metric)
        if candidate is None:
            raise RuntimeError(f"Output feature {index} is not one simple polygon")
        output_polygons.append(candidate)
        required_source = _required_cover_source(group.source, config)
        passed, metrics = _qualifies(
            candidate,
            required_source,
            config,
            design_margin=False,
        )
        if metrics is None:
            raise RuntimeError(f"Output feature {index} cannot be measured")
        uncovered = group.source.difference(
            candidate.buffer(config.coverage_tolerance_m)
        ).area
        row = {
            "output_index": index,
            "source_labels": ",".join(group.source_labels),
            "source_area_km2": group.source.area / 1_000_000.0,
            "output_area_km2": metrics.area_m2 / 1_000_000.0,
            "added_area_km2": (
                metrics.area_m2 - group.source.area
            )
            / 1_000_000.0,
            "minimum_edge_km": metrics.minimum_edge_m / 1_000.0,
            "maximum_edge_km": metrics.maximum_edge_m / 1_000.0,
            "minimum_width_km": metrics.minimum_width_m / 1_000.0,
            "minimum_interior_angle_deg": metrics.minimum_interior_angle_deg,
            "vertices": metrics.vertex_count,
            "effective_corners": metrics.effective_corner_count,
            "holes": len(candidate.interiors),
            "valid": candidate.is_valid,
            "uncovered_m2": uncovered,
            "passed": passed and uncovered <= 1.0,
            "method": group.method,
        }
        rows.append(row)
    uncovered_total = sum(float(row["uncovered_m2"]) for row in rows)
    if uncovered_total > 1.0 or not all(bool(row["passed"]) for row in rows):
        raise RuntimeError(
            "Written output failed strict validation; "
            f"uncovered={uncovered_total:.6f} m2"
        )
    return rows, uncovered_total


def _validate_global_spatial_coverage(
    source_dataset: VectorDataset,
    output_path: Path,
) -> tuple[float, str, list[dict[str, object]]]:
    """Validate coverage without trusting record order or MC_SRCS fields."""
    written = read_vector(output_path)
    output_union = unary_union(
        [
            part
            for feature in written.features
            for part in _polygon_parts(feature.geometry)
        ]
    )
    rows: list[dict[str, object]] = []
    total_uncovered = 0.0
    unit = (
        "m2"
        if source_dataset.geometry_kind == "polygon"
        else "m"
        if source_dataset.geometry_kind == "line"
        else "points"
    )
    for feature_number, feature in enumerate(source_dataset.features, start=1):
        parts = _coverage_parts(feature.geometry)
        for part_number, part in enumerate(parts, start=1):
            label = (
                str(feature_number)
                if len(parts) == 1
                else f"{feature_number}.{part_number}"
            )
            projector = _LocalProjector(source_dataset.crs, part)
            source_metric = projector.to_metric(part)
            output_metric = projector.to_metric(output_union)
            difference = source_metric.difference(output_metric)
            if unit == "m2":
                uncovered = difference.area
                covered = uncovered <= 0.001
            elif unit == "m":
                uncovered = difference.length
                covered = uncovered <= 0.001
            else:
                uncovered = 0.0 if output_metric.covers(source_metric) else 1.0
                covered = uncovered == 0.0
            total_uncovered += uncovered
            rows.append(
                {
                    "source_label": label,
                    "uncovered_measure": uncovered,
                    "uncovered_unit": unit,
                    "covered": covered,
                }
            )
    failed = [row for row in rows if not bool(row["covered"])]
    if failed:
        labels = ",".join(str(row["source_label"]) for row in failed[:12])
        raise RuntimeError(
            "Global spatial coverage failed after writing; "
            f"uncovered={total_uncovered:.6f} {unit}, sources={labels}"
        )
    return total_uncovered, unit, rows


def _write_csv(path: Path, rows: Sequence[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _draw_preview(
    path: Path,
    source_parts: Sequence[BaseGeometry],
    output_parts: Sequence[Polygon],
) -> None:
    width_px = 2000
    height_px = 1400
    padding = 45
    all_geometry = unary_union([*source_parts, *output_parts])
    minimum_x, minimum_y, maximum_x, maximum_y = all_geometry.bounds
    span_x = max(1.0, maximum_x - minimum_x)
    span_y = max(1.0, maximum_y - minimum_y)
    scale = min(
        (width_px - 2 * padding) / span_x,
        (height_px - 2 * padding) / span_y,
    )

    def transform_point(point: tuple[float, float]) -> tuple[int, int]:
        return (
            round(padding + (point[0] - minimum_x) * scale),
            round(height_px - padding - (point[1] - minimum_y) * scale),
        )

    image = Image.new("RGB", (width_px, height_px), "white")
    source_layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    source_draw = ImageDraw.Draw(source_layer)
    for source in source_parts:
        for part in _coverage_parts(source):
            if isinstance(part, Polygon):
                source_draw.polygon(
                    [transform_point(item) for item in part.exterior.coords],
                    fill=(86, 180, 110, 145),
                    outline=(28, 126, 58, 230),
                    width=1,
                )
            elif isinstance(part, LineString):
                source_draw.line(
                    [transform_point(item) for item in part.coords],
                    fill=(28, 126, 58, 255),
                    width=4,
                    joint="curve",
                )
            elif isinstance(part, Point):
                x_px, y_px = transform_point((part.x, part.y))
                source_draw.ellipse(
                    (x_px - 5, y_px - 5, x_px + 5, y_px + 5),
                    fill=(28, 126, 58, 255),
                    outline=(10, 75, 35, 255),
                    width=1,
                )
    image = Image.alpha_composite(image.convert("RGBA"), source_layer)
    output_layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    output_draw = ImageDraw.Draw(output_layer)
    for polygon in output_parts:
        output_draw.polygon(
            [transform_point(item) for item in polygon.exterior.coords],
            fill=(232, 69, 69, 28),
            outline=(220, 25, 25, 255),
            width=3,
        )
    image = Image.alpha_composite(image, output_layer)
    image.convert("RGB").save(path, quality=95)


def _draw_detail_preview(
    path: Path,
    source_groups: Sequence[BaseGeometry],
    output_parts: Sequence[Polygon],
    source_labels: Sequence[str],
) -> None:
    columns = 5
    panel_width = 360
    panel_height = 280
    rows = math.ceil(len(output_parts) / columns)
    image = Image.new(
        "RGB",
        (columns * panel_width, rows * panel_height),
        "white",
    )
    draw = ImageDraw.Draw(image, "RGBA")
    for panel_index, (source, output, label) in enumerate(
        zip(source_groups, output_parts, source_labels)
    ):
        column = panel_index % columns
        row = panel_index // columns
        left_px = column * panel_width
        top_px = row * panel_height
        minimum_x, minimum_y, maximum_x, maximum_y = unary_union(
            [source, output]
        ).bounds
        span_x = max(1e-9, maximum_x - minimum_x)
        span_y = max(1e-9, maximum_y - minimum_y)
        padding = 22
        title_height = 22
        scale = min(
            (panel_width - 2 * padding) / span_x,
            (panel_height - title_height - 2 * padding) / span_y,
        )

        def panel_point(point: tuple[float, float]) -> tuple[int, int]:
            return (
                round(left_px + padding + (point[0] - minimum_x) * scale),
                round(
                    top_px
                    + panel_height
                    - padding
                    - (point[1] - minimum_y) * scale
                ),
            )

        for part in _coverage_parts(source):
            if isinstance(part, Polygon):
                draw.polygon(
                    [panel_point(item) for item in part.exterior.coords],
                    fill=(86, 180, 110, 145),
                    outline=(28, 126, 58, 230),
                    width=1,
                )
            elif isinstance(part, LineString):
                draw.line(
                    [panel_point(item) for item in part.coords],
                    fill=(28, 126, 58, 255),
                    width=4,
                    joint="curve",
                )
            elif isinstance(part, Point):
                x_px, y_px = panel_point((part.x, part.y))
                draw.ellipse(
                    (x_px - 5, y_px - 5, x_px + 5, y_px + 5),
                    fill=(28, 126, 58, 255),
                    outline=(10, 75, 35, 255),
                    width=1,
                )
        draw.line(
            [panel_point(item) for item in output.exterior.coords],
            fill=(220, 25, 25, 255),
            width=3,
            joint="curve",
        )
        draw.rectangle(
            (
                left_px,
                top_px,
                left_px + panel_width - 1,
                top_px + panel_height - 1,
            ),
            outline=(205, 205, 205, 255),
            width=1,
        )
        draw.text(
            (left_px + 8, top_px + 5),
            f"OUT {panel_index + 1}  SRC {label}",
            fill=(20, 20, 20, 255),
        )
    image.save(path, quality=95)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Create a minimum-redundancy covering SHP for commercial "
            "satellite imagery procurement."
        )
    )
    parser.add_argument("--input", required=True, help="Input polygon SHP")
    parser.add_argument("--output", required=True, help="Output polygon SHP")
    parser.add_argument("--report", help="JSON validation report")
    parser.add_argument("--csv", help="Per-output validation CSV")
    parser.add_argument("--preview", help="PNG overlay: source green, output red")
    parser.add_argument(
        "--seed-output",
        help=(
            "Optional already-compliant one-feature-per-source SHP. "
            "Reuses it before economic merging so a completed run can resume."
        ),
    )
    parser.add_argument(
        "--refine-source-labels",
        default="",
        help=(
            "Comma-separated source labels to recompute even when "
            "--seed-output is supplied, for example: 34,60"
        ),
    )
    parser.add_argument("--min-edge-km", type=float, default=5.0)
    parser.add_argument("--min-width-km", type=float, default=5.0)
    parser.add_argument("--min-area-km2", type=float, default=25.0)
    parser.add_argument("--min-angle-deg", type=float, default=60.0)
    parser.add_argument(
        "--coverage-guard-m",
        type=float,
        default=5.0,
        help="Required outward safety guard around the complete input geometry",
    )
    parser.add_argument(
        "--merge-distance-km",
        type=float,
        default=5.0,
        help="Economically merge source parts at or below this distance; 0 disables",
    )
    parser.add_argument("--maximum-group-parts", type=int, default=8)
    parser.add_argument(
        "--search-level",
        choices=("fast", "balanced", "deep"),
        default="balanced",
    )
    return parser


def main() -> int:
    args = _parser().parse_args()
    started = time.perf_counter()
    input_path = Path(args.input).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    report_path = (
        Path(args.report).expanduser().resolve()
        if args.report
        else output_path.with_name(f"{output_path.stem}_validation.json")
    )
    csv_path = (
        Path(args.csv).expanduser().resolve()
        if args.csv
        else output_path.with_name(f"{output_path.stem}_validation.csv")
    )
    preview_path = (
        Path(args.preview).expanduser().resolve()
        if args.preview
        else output_path.with_name(f"{output_path.stem}_preview.png")
    )
    detail_preview_path = output_path.with_name(
        f"{output_path.stem}_preview_details.png"
    )
    config = ConstraintConfig(
        min_edge_m=args.min_edge_km * 1_000.0,
        min_width_m=args.min_width_km * 1_000.0,
        min_area_m2=args.min_area_km2 * 1_000_000.0,
        min_interior_angle_deg=args.min_angle_deg,
        coverage_guard_m=max(0.0, args.coverage_guard_m),
    )

    dataset = read_vector(input_path)
    groups = _build_initial_groups(dataset)
    source_parts = [group.source for group in groups]
    source_original_parts = [group.source_original for group in groups]
    source_sum_area = sum(part.area for part in source_parts)
    print(
        f"input features={len(dataset.features)}, geometry parts={len(groups)}, "
        f"source sum={source_sum_area / 1_000_000.0:.6f} km2",
        flush=True,
    )

    seed_dataset = (
        read_vector(Path(args.seed_output).expanduser().resolve())
        if args.seed_output
        else None
    )
    if seed_dataset is not None and len(seed_dataset.features) != len(groups):
        raise ValueError(
            "--seed-output must contain exactly one feature for every "
            "input polygon part"
        )
    refine_labels = {
        item.strip()
        for item in args.refine_source_labels.split(",")
        if item.strip()
    }
    for index, group in enumerate(groups, start=1):
        reused = False
        should_refine = bool(refine_labels.intersection(group.source_labels))
        if seed_dataset is not None and not should_refine:
            seed_metric = group.projector.to_metric(
                seed_dataset.features[index - 1].geometry
            )
            seed_polygon = _single_polygon(seed_metric)
            if seed_polygon is not None:
                required_source = _required_cover_source(group.source, config)
                valid, metrics = _qualifies(
                    seed_polygon,
                    required_source,
                    config,
                    design_margin=True,
                )
                if valid and metrics is not None:
                    group.polygon = seed_polygon
                    group.metrics = metrics
                    group.method = "reused-compliant-seed"
                    reused = True
        if not reused:
            _optimize_group(group, config, search_level=args.search_level)
        assert group.metrics is not None
        print(
            f"[{index}/{len(groups)}] source={group.source_labels[0]} "
            f"{group.source.area / 1_000_000.0:.3f} -> "
            f"{group.metrics.area_m2 / 1_000_000.0:.3f} km2, "
            f"edge>={group.metrics.minimum_edge_m / 1_000.0:.3f} km, "
            f"width={group.metrics.minimum_width_m / 1_000.0:.3f} km, "
            f"angle={group.metrics.minimum_interior_angle_deg:.2f} deg, "
            f"method={group.method}",
            flush=True,
        )

    groups = _merge_groups_if_economic(
        groups,
        dataset.crs,
        config,
        merge_distance_m=args.merge_distance_km * 1_000.0,
        maximum_group_parts=args.maximum_group_parts,
        search_level=args.search_level,
    )
    output_dataset = _output_dataset(dataset, groups)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_vector(output_dataset, output_path)
    rows, uncovered_total = _validate_written_output(
        output_path,
        groups,
        config,
    )
    global_uncovered_total, global_uncovered_unit, global_coverage_rows = (
        _validate_global_spatial_coverage(dataset, output_path)
    )
    _write_csv(csv_path, rows)

    written_dataset = read_vector(output_path)
    output_original_parts = [
        _single_polygon(feature.geometry)
        for feature in written_dataset.features
    ]
    output_original_parts = [
        item for item in output_original_parts if item is not None
    ]
    _draw_preview(
        preview_path,
        source_original_parts,
        output_original_parts,
    )
    _draw_detail_preview(
        detail_preview_path,
        [group.source_original for group in groups],
        output_original_parts,
        [",".join(group.source_labels) for group in groups],
    )

    output_sum_area = sum(float(row["output_area_km2"]) for row in rows)
    source_sum_area_km2 = source_sum_area / 1_000_000.0
    grouped_source_area_km2 = sum(
        group.source.area for group in groups
    ) / 1_000_000.0
    elapsed = time.perf_counter() - started
    report = {
        "algorithm": "minimum-redundancy constrained outer polygon",
        "global_optimum_claimed": False,
        "input": str(input_path),
        "output": str(output_path),
        "crs": dataset.crs.to_string(),
        "constraints": {
            "complete_coverage": True,
            "coverage_guard_m": config.coverage_guard_m,
            "minimum_edge_km": args.min_edge_km,
            "minimum_width_km": args.min_width_km,
            "minimum_area_km2_per_output": args.min_area_km2,
            "minimum_interior_angle_deg": args.min_angle_deg,
            "minimum_vertices": config.minimum_vertices,
            "minimum_effective_corners": config.minimum_effective_corners,
            "no_holes": True,
            "no_self_intersection": True,
            "merge_distance_km": args.merge_distance_km,
        },
        "input_feature_count": len(dataset.features),
        "input_geometry_kind": dataset.geometry_kind,
        "input_geometry_part_count": len(source_parts),
        "input_polygon_part_count": (
            len(source_parts) if dataset.geometry_kind == "polygon" else None
        ),
        "output_feature_count": len(rows),
        "source_sum_area_km2": source_sum_area_km2,
        "source_grouped_union_area_km2": grouped_source_area_km2,
        "output_sum_area_km2": output_sum_area,
        "sum_added_area_km2": output_sum_area - source_sum_area_km2,
        "sum_added_percentage": (
            (output_sum_area - source_sum_area_km2)
            / source_sum_area_km2
            * 100.0
            if source_sum_area_km2 > 0
            else None
        ),
        "minimum_output_area_km2": min(
            float(row["output_area_km2"]) for row in rows
        ),
        "minimum_output_edge_km": min(
            float(row["minimum_edge_km"]) for row in rows
        ),
        "minimum_output_width_km": min(
            float(row["minimum_width_km"]) for row in rows
        ),
        "minimum_output_angle_deg": min(
            float(row["minimum_interior_angle_deg"]) for row in rows
        ),
        "minimum_output_vertices": min(int(row["vertices"]) for row in rows),
        "minimum_effective_corners": min(
            int(row["effective_corners"]) for row in rows
        ),
        "total_uncovered_m2": uncovered_total,
        "global_spatial_uncovered_measure": global_uncovered_total,
        "global_spatial_uncovered_unit": global_uncovered_unit,
        "global_spatial_uncovered_m2": (
            global_uncovered_total
            if global_uncovered_unit == "m2"
            else None
        ),
        "global_spatial_uncovered_m": (
            global_uncovered_total
            if global_uncovered_unit == "m"
            else None
        ),
        "global_spatial_uncovered_points": (
            global_uncovered_total
            if global_uncovered_unit == "points"
            else None
        ),
        "global_spatial_coverage_rows": global_coverage_rows,
        "all_outputs_passed": all(bool(row["passed"]) for row in rows),
        "elapsed_seconds": elapsed,
        "validation_csv": str(csv_path),
        "preview_png": str(preview_path),
        "detail_preview_png": str(detail_preview_path),
        "rows": rows,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    summary = {
        key: value
        for key, value in report.items()
        if key not in {"rows", "global_spatial_coverage_rows"}
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
