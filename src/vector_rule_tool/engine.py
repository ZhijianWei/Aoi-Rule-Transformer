from __future__ import annotations

import csv
import math
import multiprocessing
import os
from bisect import bisect_right
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence

from pyproj import CRS, Transformer
from shapely import force_2d, make_valid
from shapely.affinity import translate as translate_geometry
from shapely.geometry import (
    GeometryCollection,
    LineString,
    MultiPoint,
    MultiPolygon,
    Point,
    Polygon,
    box,
)
from shapely.geometry.base import BaseGeometry
from shapely.geometry.polygon import orient
from shapely.ops import transform, unary_union

from .models import (
    MODE_BUFFER,
    MODE_RECTANGLE,
    MODE_REGULARIZED,
    MODE_SQUARE,
    DatasetSummary,
    FeatureReport,
    FieldSpec,
    GeometryMetrics,
    ProcessResult,
    ProgressCallback,
    RuleConfig,
    VectorDataset,
    VectorFeature,
)
from .vector_io import read_vector, write_vector


class GeometryRuleError(RuntimeError):
    pass


# Ten square metres is negligible for purchasing cost, but survives the
# geographic <-> local-metre projection round trip so ArcGIS still measures
# every polygon at or above the requested square-kilometre floor.
_STRICT_AREA_SAFETY_KM2 = 0.00001
_MINIMUM_EFFECTIVE_CORNER_TURN_DEGREES = 5.0


def _required_area_m2(rule: RuleConfig) -> float:
    if rule.min_area_km2 <= 0:
        return 0.0
    return (rule.min_area_km2 + _STRICT_AREA_SAFETY_KM2) * 1_000_000.0


class _LocalProjector:
    """Project one local working group to metres and back to its source CRS."""

    def __init__(self, source_crs: CRS, geometry: BaseGeometry):
        representative = geometry.representative_point()
        try:
            source_key = source_crs.to_wkt()
            to_wgs84 = _cached_transformer(source_key, "EPSG:4326")
            lon, lat = to_wgs84.transform(representative.x, representative.y)
        except Exception as exc:
            raise GeometryRuleError(f"坐标系无法转换到 WGS84: {exc}") from exc
        if not (math.isfinite(lon) and math.isfinite(lat) and -90 <= lat <= 90):
            raise GeometryRuleError("要素坐标无法建立局部米制投影，请检查 CRS 是否正确")
        if -80.0 <= lat <= 84.0:
            zone = max(1, min(60, int((lon + 180.0) // 6.0) + 1))
            metric_key = f"EPSG:{32600 + zone if lat >= 0 else 32700 + zone}"
        else:
            centre_lat = round(lat, 1)
            centre_lon = round(lon, 1)
            metric_key = (
                f"+proj=laea +lat_0={centre_lat:.1f} +lon_0={centre_lon:.1f} "
                "+datum=WGS84 +units=m +no_defs +type=crs"
            )
        self._forward = _cached_transformer(source_key, metric_key)
        self._inverse = _cached_transformer(metric_key, source_key)

    def to_metric(self, geometry: BaseGeometry) -> BaseGeometry:
        return force_2d(transform(self._forward.transform, geometry))

    def from_metric(self, geometry: BaseGeometry) -> BaseGeometry:
        return force_2d(transform(self._inverse.transform, geometry))


@lru_cache(maxsize=256)
def _cached_transformer(source_definition: str, target_definition: str) -> Transformer:
    return Transformer.from_crs(
        CRS.from_user_input(source_definition),
        CRS.from_user_input(target_definition),
        always_xy=True,
    )


def _prepare_provisional_task(
    payload: tuple[VectorFeature, CRS, RuleConfig],
) -> tuple[BaseGeometry, BaseGeometry, FeatureReport]:
    """Pickle-safe independent feature task for Windows process workers."""

    feature, source_crs, rule = payload
    clean_geometry, _ = _prepare_input_geometry(
        feature.geometry,
        rule.repair_invalid,
        feature.source_index,
    )
    new_geometry, report = _apply_rule(
        feature.geometry,
        source_crs,
        rule,
        feature.source_index,
    )
    return clean_geometry, new_geometry, report


def analyze_vector(
    input_path: str | Path,
    rule: RuleConfig,
    progress: ProgressCallback | None = None,
) -> DatasetSummary:
    rule.validate()
    dataset = read_vector(input_path)
    reports: list[FeatureReport] = []
    geometry_types: Counter[str] = Counter()
    invalid_count = 0
    noncompliant_count = 0
    total = len(dataset.features)

    for position, feature in enumerate(dataset.features, start=1):
        original_invalid = not feature.geometry.is_valid
        invalid_count += int(original_invalid)
        geometry_types[feature.geometry.geom_type] += 1
        prepared, repaired = _prepare_input_geometry(
            feature.geometry,
            rule.repair_invalid,
            feature.source_index,
        )
        projector = _LocalProjector(dataset.crs, prepared)
        metrics = _metrics(projector.to_metric(prepared))
        if (
            rule.mode == MODE_REGULARIZED
            and rule.min_side_km > 0
            and isinstance(prepared, (MultiPolygon, MultiPoint))
        ):
            part_metrics = [
                _metrics(
                    _LocalProjector(
                        dataset.crs,
                        part,
                    ).to_metric(part)
                )
                for part in prepared.geoms
            ]
            compliant = all(
                _meets(item, rule)
                for item in part_metrics
            )
        else:
            compliant = _meets(metrics, rule)
        noncompliant_count += int(not compliant)
        status = "已达标" if compliant else "不达标"
        if compliant and rule.extra_buffer_km > 0:
            status = "额外外扩"
        reports.append(
            FeatureReport(
                index=feature.source_index,
                status=status,
                changed=False,
                repaired=repaired,
                before=metrics,
                after=metrics,
                note="分析时已临时修复无效几何" if repaired else "",
                source_indices=[feature.source_index],
            )
        )
        _notify(progress, position, total, f"正在检查第 {position}/{total} 个要素")

    areas = [report.before.area_km2 for report in reports]
    edges = [report.before.mean_edge_km for report in reports]
    return DatasetSummary(
        path=dataset.source_path,
        feature_count=total,
        invalid_count=invalid_count,
        geometry_types=dict(geometry_types),
        crs_label=_crs_label(dataset.crs),
        min_area_km2=min(areas),
        max_area_km2=max(areas),
        min_side_km=min(edges),
        max_side_km=max(edges),
        noncompliant_count=noncompliant_count,
        reports=reports,
    )


def process_vector(
    input_path: str | Path,
    output_path: str | Path,
    rule: RuleConfig,
    write_report: bool = True,
    progress: ProgressCallback | None = None,
) -> ProcessResult:
    rule.validate()
    dataset = read_vector(input_path)
    if rule.mode == MODE_REGULARIZED and rule.min_side_km > 0:
        # Import lazily: the optimized pipeline reuses the geometry primitives
        # in this module, while this entry point remains the public API.
        from .optimized_pipeline import process_optimized_vector

        return process_optimized_vector(
            dataset,
            output_path,
            rule,
            write_report=write_report,
            progress=progress,
        )
    total = len(dataset.features)
    prepared: list[BaseGeometry] = []
    provisional: list[BaseGeometry] = []
    provisional_reports: list[FeatureReport] = []

    logical_cpus = max(1, os.cpu_count() or 1)
    requested_workers = (
        min(rule.maximum_workers, logical_cpus)
        if rule.maximum_workers > 0
        else min(
            24,
            logical_cpus,
            max(4, math.ceil(logical_cpus * 0.75)),
        )
    )
    worker_count = min(requested_workers, total)
    if worker_count > 1 and total >= 8 and rule.mode == MODE_REGULARIZED:
        payloads = (
            (feature, dataset.crs, rule)
            for feature in dataset.features
        )
        with ProcessPoolExecutor(
            max_workers=worker_count,
            mp_context=multiprocessing.get_context("spawn"),
        ) as executor:
            prepared_results = executor.map(
                _prepare_provisional_task,
                payloads,
                chunksize=1,
            )
            for position, (clean_geometry, new_geometry, report) in enumerate(
                prepared_results,
                start=1,
            ):
                prepared.append(clean_geometry)
                provisional.append(new_geometry)
                provisional_reports.append(report)
                _notify(progress, position, total, f"正在生成第 {position}/{total} 个候选范围")
    else:
        prepared_results = map(
            _prepare_provisional_task,
            (
                (feature, dataset.crs, rule)
                for feature in dataset.features
            ),
        )
        for position, (clean_geometry, new_geometry, report) in enumerate(
            prepared_results,
            start=1,
        ):
            prepared.append(clean_geometry)
            provisional.append(new_geometry)
            provisional_reports.append(report)
            _notify(progress, position, total, f"正在生成第 {position}/{total} 个候选范围")

    candidate_groups = _fusion_groups(
        dataset.crs,
        prepared,
        provisional,
        provisional_reports,
        rule,
    )
    groups: list[list[int]] = []
    merged_cache: dict[tuple[int, ...], tuple[BaseGeometry, FeatureReport]] = {}
    for indices in candidate_groups:
        if len(indices) == 1:
            groups.append(indices)
            continue
        source_indices = [dataset.features[index].source_index for index in indices]
        merged_original = unary_union([prepared[index] for index in indices])
        merged_output, merged_report = _apply_rule(
            merged_original,
            dataset.crs,
            rule,
            source_indices[0],
            force_modify=True,
            source_indices=source_indices,
        )
        projector = _LocalProjector(dataset.crs, merged_original)
        separate_union = unary_union([provisional[index] for index in indices])
        separate_area = projector.to_metric(separate_union).area
        merged_area = projector.to_metric(merged_output).area
        if merged_area <= separate_area - 1_000.0:
            groups.append(indices)
            merged_cache[tuple(indices)] = (merged_output, merged_report)
        else:
            groups.extend([[index] for index in indices])
    matched_area_fields = (
        _matching_area_fields(dataset, provisional_reports)
        if rule.update_matching_area_fields
        else []
    )
    processed: list[VectorFeature] = []
    reports: list[FeatureReport] = []
    merged_group_count = 0

    for group_number, indices in enumerate(groups, start=1):
        source_indices = [dataset.features[index].source_index for index in indices]
        if len(indices) == 1:
            index = indices[0]
            output_geometry = provisional[index]
            report = provisional_reports[index]
            report.source_indices = source_indices
        else:
            merged_group_count += 1
            output_geometry, report = merged_cache[tuple(indices)]
            report.status = "已融合"
            report.note = (
                f"融合原要素 {','.join(str(value) for value in source_indices)}；"
                f"{report.note}"
            )

        first_feature = dataset.features[indices[0]]
        properties = dict(first_feature.properties)
        for field_name in matched_area_fields:
            field = next((item for item in dataset.fields if item.name == field_name), None)
            decimals = field.decimal if field else 6
            properties[field_name] = round(report.after.area_km2, decimals)
        if rule.add_audit_fields:
            properties.update(
                {
                    "VR_A_KM2": round(report.after.area_km2, 6),
                    "VR_ADD_KM2": round(
                        max(0.0, report.after.area_km2 - report.before.area_km2),
                        6,
                    ),
                    "VR_S_KM": round(report.after.min_side_km, 6),
                    "VR_E_KM": round(report.after.mean_edge_km, 6),
                    "VR_E_MIN": round(report.after.min_edge_km, 6),
                    "VR_E_MAX": round(report.after.max_edge_km, 6),
                    "VR_VERT": report.after.vertex_count,
                    "VR_CORNER": (
                        report.after.min_part_effective_corner_count
                    ),
                    "VR_COUNT": len(indices),
                    "VR_GROUP": group_number,
                    "VR_EDIT": _edit_state(report),
                }
            )
        processed.append(VectorFeature(output_geometry, properties, source_indices[0]))
        reports.append(report)
        _notify(
            progress,
            group_number,
            len(groups),
            f"正在优化融合组 {group_number}/{len(groups)}",
        )

    fields = list(dataset.fields)
    if rule.add_audit_fields:
        fields = _ensure_audit_fields(fields)
    output_dataset = replace(
        dataset,
        source_path=Path(output_path),
        features=processed,
        fields=fields,
        geometry_kind="polygon",
    )
    _notify(progress, len(groups), len(groups), "正在写入输出文件并校验")
    written_path, backup_path = write_vector(output_dataset, output_path)

    report_path: Path | None = None
    if write_report:
        report_path = written_path.with_name(f"{written_path.stem}_质检报告.csv")
        _write_report(report_path, reports)

    _notify(progress, len(groups), len(groups), "处理完成")
    changed_count = sum(len(report.source_indices) for report in reports if report.changed)
    return ProcessResult(
        output_path=written_path,
        report_path=report_path,
        backup_path=backup_path,
        feature_count=len(processed),
        changed_count=changed_count,
        repaired_count=sum(1 for report in provisional_reports if report.repaired),
        reports=reports,
        updated_area_fields=matched_area_fields,
        input_feature_count=total,
        output_feature_count=len(processed),
        merged_group_count=merged_group_count,
    )


def _apply_rule(
    original_geometry: BaseGeometry,
    source_crs: CRS,
    rule: RuleConfig,
    feature_index: int,
    *,
    force_modify: bool = False,
    source_indices: list[int] | None = None,
) -> tuple[BaseGeometry, FeatureReport]:
    prepared, repaired = _prepare_input_geometry(
        original_geometry,
        rule.repair_invalid,
        feature_index,
    )
    projector = _LocalProjector(source_crs, prepared)
    metric_geometry = projector.to_metric(prepared)
    before = _metrics(metric_geometry)
    compliant = _meets(before, rule)
    should_modify = force_modify or (not rule.only_noncompliant) or (not compliant)
    extra_m = rule.extra_buffer_km * 1000.0
    applied_buffer_m = 0.0
    is_point = isinstance(metric_geometry, (Point, MultiPoint))
    point_square_mode = _uses_centred_point_square(
        metric_geometry,
        rule,
        extra_m,
    )

    if is_point:
        output_metric = (
            _centred_point_square(metric_geometry, rule)
            if point_square_mode
            else _minimum_area_point_cover(
                metric_geometry,
                rule,
                extra_m=extra_m,
            )
            if rule.mode == MODE_REGULARIZED and rule.min_side_km > 0
            else _expanded_oriented_rectangle(
                metric_geometry,
                rule,
                square=True,
                extra_m=extra_m,
            )
        )
        changed = True
    elif rule.mode == MODE_BUFFER:
        polygon = _polygonal(metric_geometry, feature_index)
        threshold_buffer = _minimum_buffer(polygon, rule) if not compliant else 0.0
        applied_buffer_m = threshold_buffer + extra_m
        output_metric = (
            polygon.buffer(applied_buffer_m, quad_segs=8, join_style="round")
            if applied_buffer_m > 1e-7
            else polygon
        )
        changed = repaired or applied_buffer_m > 1e-7
    elif rule.mode == MODE_RECTANGLE:
        polygon = _polygonal(metric_geometry, feature_index)
        if should_modify:
            output_metric = _expanded_oriented_rectangle(
                polygon,
                rule,
                square=False,
                extra_m=extra_m,
            )
            changed = True
        elif extra_m > 0:
            output_metric = polygon.buffer(extra_m, join_style="mitre")
            changed = True
            applied_buffer_m = extra_m
        else:
            output_metric = polygon
            changed = repaired
    elif rule.mode == MODE_SQUARE:
        polygon = _polygonal(metric_geometry, feature_index)
        if should_modify:
            output_metric = _expanded_oriented_rectangle(
                polygon,
                rule,
                square=True,
                extra_m=extra_m,
            )
            changed = True
        elif extra_m > 0:
            output_metric = polygon.buffer(extra_m, join_style="mitre")
            changed = True
            applied_buffer_m = extra_m
        else:
            output_metric = polygon
            changed = repaired
    elif rule.mode == MODE_REGULARIZED:
        polygon = _polygonal(metric_geometry, feature_index)
        if should_modify:
            output_metric = _regularized_cover(
                polygon,
                rule,
                force_single=force_modify,
                extra_m=extra_m,
            )
            changed = True
        elif extra_m > 0:
            output_metric = polygon.buffer(extra_m, join_style="mitre")
            changed = True
            applied_buffer_m = extra_m
        else:
            output_metric = polygon
            changed = repaired
    else:
        raise GeometryRuleError(f"不支持的模式: {rule.mode}")

    output_metric = _polygonal(output_metric, feature_index)
    if changed:
        output_metric = _remove_holes(output_metric)
    if rule.mode == MODE_REGULARIZED and rule.min_side_km > 0:
        current_metrics = _metrics(output_metric)
        if not _edge_spacing_meets(current_metrics, rule.min_side_km):
            output_metric = _exact_rectangle_cover(
                metric_geometry,
                rule,
                extra_m=extra_m,
            )
    after = _metrics(output_metric)
    after_meets = _meets(after, rule) or (
        point_square_mode and _point_square_meets(after, rule)
    )
    if not after_meets or not output_metric.buffer(0.002).covers(metric_geometry):
        fallback = (
            _exact_rectangle_cover(metric_geometry, rule, extra_m=extra_m)
            if rule.mode == MODE_REGULARIZED and rule.min_side_km > 0
            else _expanded_oriented_rectangle(
                metric_geometry,
                rule,
                square=is_point or rule.mode == MODE_SQUARE,
                extra_m=extra_m,
            )
        )
        fallback = _polygonal(fallback, feature_index)
        fallback_metrics = _metrics(fallback)
        fallback_meets = _meets(fallback_metrics, rule) or (
            point_square_mode
            and _point_square_meets(fallback_metrics, rule)
        )
        if not fallback_meets:
            raise GeometryRuleError(f"第 {feature_index} 个要素处理后未通过规则校验")
        output_metric = fallback
        after = fallback_metrics
        changed = True

    if not changed:
        output_geometry = original_geometry
        status = "已达标"
    elif repaired and before == after:
        output_geometry = prepared
        status = "已修复"
    else:
        output_geometry = projector.from_metric(output_metric)
        status = "已修改"
    output_geometry = _polygonal(output_geometry, feature_index)
    note = _change_note(rule, compliant, repaired, is_point, force_modify)
    return output_geometry, FeatureReport(
        index=feature_index,
        status=status,
        changed=changed,
        repaired=repaired,
        before=before,
        after=after,
        applied_buffer_km=applied_buffer_m / 1000.0,
        note=note,
        source_indices=source_indices or [feature_index],
    )


def _uses_centred_point_square(
    geometry: BaseGeometry,
    rule: RuleConfig,
    extra_m: float,
) -> bool:
    """Use the requested L x L point tile when it can meet the area floor."""

    if not isinstance(geometry, Point):
        return False
    if (
        rule.mode != MODE_REGULARIZED
        or rule.min_side_km <= 0
        or extra_m > 1e-9
    ):
        return False
    square_area_km2 = rule.min_side_km * rule.min_side_km
    return square_area_km2 + 1e-9 >= rule.min_area_km2


def _centred_point_square(
    geometry: Point,
    rule: RuleConfig,
) -> Polygon:
    half_edge_m = rule.min_side_km * 500.0
    return box(
        geometry.x - half_edge_m,
        geometry.y - half_edge_m,
        geometry.x + half_edge_m,
        geometry.y + half_edge_m,
    )


def _point_square_meets(
    metrics: GeometryMetrics,
    rule: RuleConfig,
) -> bool:
    """Point-tile exception: a strict 5 x 5 square is exactly 25 km²."""

    area_tol = max(1e-9, rule.min_area_km2 * 1e-9)
    return (
        metrics.area_km2 + area_tol >= rule.min_area_km2
        and _edge_spacing_meets(metrics, rule.min_side_km)
        and metrics.min_part_vertex_count >= 4
        and metrics.min_part_effective_corner_count >= 4
    )


def _minimum_area_point_cover(
    geometry: Point | MultiPoint,
    rule: RuleConfig,
    *,
    extra_m: float,
) -> Polygon:
    """Create the smallest compact exact-edge polygon that covers point input."""

    target_edge_m = rule.min_side_km * 1000.0
    required_area_m2 = _required_area_m2(rule)
    cover_target: BaseGeometry = geometry
    if extra_m > 0:
        cover_target = geometry.buffer(extra_m, quad_segs=16)

    candidates = _centred_equilateral_candidates(
        cover_target,
        target_edge_m,
        required_area_m2,
    )
    accepted = [
        candidate
        for candidate in candidates
        if (
            candidate.is_valid
            and len(candidate.exterior.coords) - 1 >= 4
            and candidate.buffer(0.05).covers(cover_target)
            and candidate.area + 0.01 >= required_area_m2
            and _edge_spacing_meets(_metrics(candidate), rule.min_side_km)
            and _maximum_turn_angle_degrees(candidate) <= 150.0 + 1e-7
        )
    ]
    if accepted:
        return min(
            accepted,
            key=lambda item: (
                item.area,
                item.boundary.hausdorff_distance(cover_target),
                item.length,
            ),
        )

    # MultiPoint features and a user-requested extra buffer can be wider than
    # the minimum-area compact shape. Convert that footprint to a tiny polygon
    # and reuse the general exact-edge covering solver.
    polygon_target = cover_target
    if isinstance(polygon_target, (Point, MultiPoint)):
        polygon_target = polygon_target.convex_hull.buffer(0.05, quad_segs=2)
    polygon_target = _polygonal(polygon_target, 0)
    return _regularized_cover(
        polygon_target,
        rule,
        force_single=True,
        extra_m=0.0,
    )


def _centred_equilateral_candidates(
    source: BaseGeometry,
    target_edge_m: float,
    required_area_m2: float,
    *,
    phase_count: int = 24,
) -> list[Polygon]:
    """Return compact, rotatable exact-edge polygons near the area floor."""

    if target_edge_m <= 0:
        return []
    # These prototypes are convex, so the convex-hull area is the first
    # attainable lower bound for a covering translation.
    target_area = max(required_area_m2, source.convex_hull.area + 0.01)
    prototypes: list[Polygon] = []

    pentagon = _symmetric_pentagon_for_area(target_edge_m, target_area)
    if pentagon is not None:
        prototypes.append(pentagon)

    minimum_even_count = 4
    while minimum_even_count <= 160:
        maximum_area = (
            minimum_even_count
            * target_edge_m
            * target_edge_m
            / (4.0 * math.tan(math.pi / minimum_even_count))
        )
        if maximum_area + 0.01 >= target_area:
            break
        minimum_even_count += 2
    for count in range(minimum_even_count, min(162, minimum_even_count + 8), 2):
        candidate = _symmetric_even_polygon_for_area(
            target_edge_m,
            target_area,
            count,
        )
        if candidate is not None:
            prototypes.append(candidate)

    if not prototypes:
        return []

    centre = source.centroid
    result: list[Polygon] = []
    for prototype in prototypes:
        prototype_centre = prototype.centroid
        centred_points = [
            (
                point[0] - prototype_centre.x,
                point[1] - prototype_centre.y,
            )
            for point in list(prototype.exterior.coords)[:-1]
        ]
        for phase_index in range(phase_count):
            angle = math.tau * phase_index / phase_count
            cosine = math.cos(angle)
            sine = math.sin(angle)
            rotated = orient(
                Polygon(
                    [
                        (
                            cosine * point[0] - sine * point[1],
                            sine * point[0] + cosine * point[1],
                        )
                        for point in centred_points
                    ]
                ),
                sign=1.0,
            )
            result.append(
                translate_geometry(rotated, xoff=centre.x, yoff=centre.y)
            )
            translated_cover = _translate_convex_polygon_to_cover(rotated, source)
            if translated_cover is not None:
                result.append(translated_cover)
    return result


def _translate_convex_polygon_to_cover(
    prototype: Polygon,
    source: BaseGeometry,
) -> Polygon | None:
    """Find a translation of a convex prototype that contains the source hull."""

    hull = source.convex_hull
    if hull.area > prototype.area + 0.01:
        return None
    if isinstance(hull, Point):
        return translate_geometry(prototype, xoff=hull.x, yoff=hull.y)
    hull_points = (
        list(hull.exterior.coords)[:-1]
        if isinstance(hull, Polygon)
        else list(hull.coords)
    )
    reflected = Polygon(
        [(-point[0], -point[1]) for point in list(prototype.exterior.coords)[:-1]]
    )
    feasible: BaseGeometry | None = None
    for point in hull_points:
        shifted = translate_geometry(reflected, xoff=point[0], yoff=point[1])
        feasible = shifted if feasible is None else feasible.intersection(shifted)
        if feasible.is_empty:
            return None
    if feasible is None or feasible.is_empty:
        return None
    translation = feasible.representative_point()
    candidate = translate_geometry(
        prototype,
        xoff=translation.x,
        yoff=translation.y,
    )
    return orient(candidate, sign=1.0)


def _symmetric_pentagon_for_area(
    target_edge_m: float,
    target_area_m2: float,
) -> Polygon | None:
    """Five equal edges with continuously adjustable area and no sharp reversal."""

    def build(parameter: float) -> Polygon:
        half_edge = target_edge_m / 2.0
        first_drop = math.sqrt(
            max(0.0, target_edge_m * target_edge_m - parameter * parameter)
        )
        second_drop = math.sqrt(
            max(
                0.0,
                target_edge_m * target_edge_m - (half_edge - parameter) ** 2,
            )
        )
        return orient(
            Polygon(
                [
                    (0.0, 0.0),
                    (parameter, -first_drop),
                    (half_edge, -first_drop - second_drop),
                    (-half_edge, -first_drop - second_drop),
                    (-parameter, -first_drop),
                ]
            ),
            sign=1.0,
        )

    low = 0.0
    high = target_edge_m / 2.0
    if build(high).area + 0.01 < target_area_m2:
        return None
    for _ in range(70):
        middle = (low + high) / 2.0
        if build(middle).area >= target_area_m2:
            high = middle
        else:
            low = middle
    candidate = build(high)
    if (
        candidate.area + 0.01 >= target_area_m2
        and _maximum_turn_angle_degrees(candidate) <= 150.0 + 1e-7
    ):
        return candidate
    return None


def _symmetric_even_polygon_for_area(
    target_edge_m: float,
    target_area_m2: float,
    count: int,
) -> Polygon | None:
    """Build a convex centrally symmetric 2m-gon with exact edge lengths."""

    if count < 4 or count % 2:
        return None
    half_count = count // 2
    if half_count <= 1:
        return None

    def build(span: float) -> Polygon:
        half_directions = [
            -span / 2.0 + span * index / (half_count - 1)
            for index in range(half_count)
        ]
        directions = half_directions + [
            direction + math.pi for direction in half_directions
        ]
        points = [(0.0, 0.0)]
        x = 0.0
        y = 0.0
        for direction in directions[:-1]:
            x += target_edge_m * math.cos(direction)
            y += target_edge_m * math.sin(direction)
            points.append((x, y))
        return orient(Polygon(points), sign=1.0)

    # A span below 30 degrees would make the closing turn exceed the
    # no-spike limit of 150 degrees.
    low_span = math.pi / 6.0
    high_span = (half_count - 1) * math.pi / half_count
    low_candidate = build(low_span)
    high_candidate = build(high_span)
    if high_candidate.area + 0.01 < target_area_m2:
        return None
    if low_candidate.area >= target_area_m2:
        return low_candidate
    for _ in range(70):
        middle = (low_span + high_span) / 2.0
        candidate = build(middle)
        if candidate.area >= target_area_m2:
            high_span = middle
        else:
            low_span = middle
    candidate = build(high_span)
    if _maximum_turn_angle_degrees(candidate) <= 150.0 + 1e-7:
        return candidate
    return None


def _regularized_cover(
    geometry: Polygon | MultiPolygon,
    rule: RuleConfig,
    *,
    force_single: bool,
    extra_m: float,
) -> Polygon | MultiPolygon:
    source = _remove_holes(geometry)
    required_area = _required_area_m2(rule)
    target_edge = rule.min_side_km * 1000.0

    if target_edge <= 0:
        if source.area + 0.01 >= required_area and not force_single and extra_m <= 0:
            return source
        return _expanded_oriented_rectangle(source, rule, square=False, extra_m=extra_m)

    guides = _v21_style_guides(
        source,
        rule,
        force_single=force_single,
        extra_m=extra_m,
    )
    if not guides:
        return _exact_rectangle_cover(source, rule, extra_m=extra_m)

    # v2.1 selected the valid covering candidate nearest to the original
    # boundary. Keep that result as the geometric reference, then fit a closed
    # equilateral polygon to it. This avoids the v2.2 "one tiny anchor gap ->
    # one five-kilometre spike" failure mode.
    guides.sort(
        key=lambda item: (
            item.boundary.hausdorff_distance(source.boundary),
            item.area,
            abs(_metrics(item).mean_edge_km - rule.min_side_km),
        )
    )
    reference = guides[0]
    accepted: list[tuple[Polygon, Polygon | None]] = []
    accepted.extend(
        (candidate, None)
        for candidate in _centred_equilateral_candidates(
            source,
            target_edge,
            required_area,
            phase_count=(
                6
                if rule.cover_search_level == 0
                else 12
                if rule.cover_search_level == 1
                else 24
            ),
        )
    )
    guide_indices: list[int] = []
    smallest_guide_area = min(item.area for item in guides)
    reasonable_perimeter_guides = [
        index
        for index in range(len(guides))
        if guides[index].area <= smallest_guide_area * 1.6
    ]
    if rule.cover_search_level == 0:
        proposed_guide_indices = (
            [0]
            + sorted(
                range(len(guides)),
                key=lambda value: (
                    guides[value].area,
                    guides[value].boundary.hausdorff_distance(
                        source.boundary
                    ),
                ),
            )[:1]
        )
    elif rule.cover_search_level == 1:
        proposed_guide_indices = (
            list(range(min(2, len(guides))))
            + sorted(
                range(len(guides)),
                key=lambda value: (
                    guides[value].area,
                    guides[value].boundary.hausdorff_distance(
                        source.boundary
                    ),
                ),
            )[:3]
            + sorted(
                reasonable_perimeter_guides,
                key=lambda value: (
                    guides[value].length,
                    guides[value].area,
                ),
            )[:2]
        )
    else:
        proposed_guide_indices = (
            list(range(min(4, len(guides))))
            + sorted(
                range(len(guides)),
                key=lambda value: (
                    guides[value].area,
                    guides[value].boundary.hausdorff_distance(
                        source.boundary
                    ),
                ),
            )[:5]
            + sorted(
                reasonable_perimeter_guides,
                key=lambda value: (
                    guides[value].length,
                    guides[value].area,
                ),
            )[:5]
        )
    for index in proposed_guide_indices:
        if index not in guide_indices:
            guide_indices.append(index)

    for index in guide_indices:
        guide = guides[index]
        accepted.extend(
            (candidate, guide)
            for candidate in _smooth_equilateral_candidates(
                guide,
                source,
                target_edge,
                required_area,
                phase_count=(
                    6
                    if rule.cover_search_level == 0
                    else 12
                    if rule.cover_search_level == 1
                    else 24
                ),
            )
        )

    rectangle = _exact_rectangle_cover(source, rule, extra_m=extra_m)
    accepted.append((rectangle, None))
    accepted = [
        (candidate, guide)
        for candidate, guide in accepted
        if (
            candidate.is_valid
            and len(candidate.exterior.coords) - 1 >= 4
            and candidate.buffer(0.05).covers(source)
            and candidate.area + 0.01 >= required_area
            and _edge_spacing_meets(_metrics(candidate), rule.min_side_km)
            and _maximum_turn_angle_degrees(candidate) <= 150.0
        )
    ]
    if not accepted:
        raise GeometryRuleError("无法生成无尖刺的严格等边覆盖面")

    best, best_guide = min(
        accepted,
        key=lambda entry: (
            entry[0].area,
            entry[0].boundary.hausdorff_distance(source.boundary),
            entry[0].boundary.hausdorff_distance(reference.boundary),
            _maximum_turn_angle_degrees(entry[0]),
        ),
    )
    seed_by_vertex_count: dict[int, Polygon] = {}
    for accepted_candidate, _ in accepted:
        if accepted_candidate.area > best.area * 1.20:
            continue
        count = len(accepted_candidate.exterior.coords) - 1
        previous = seed_by_vertex_count.get(count)
        if previous is None or accepted_candidate.area < previous.area:
            seed_by_vertex_count[count] = accepted_candidate
    lower_bound = max(source.area, required_area)
    if (
        best_guide is not None
        and best.area > lower_bound * 1.05 + 1_000_000.0
        and len(best.exterior.coords) - 1 >= 6
        and rule.cover_search_level > 0
    ):
        dense_candidates = _marching_equilateral_candidates(
            best_guide,
            source,
            target_edge,
            required_area,
            phase_count=(
                32
                if rule.cover_search_level == 1
                else 96
            ),
            count_offset_start=-12,
            count_offset_end=3,
            allow_closure_repair=True,
        )
        for dense_candidate in dense_candidates:
            count = len(dense_candidate.exterior.coords) - 1
            previous = seed_by_vertex_count.get(count)
            if previous is None or dense_candidate.area < previous.area:
                seed_by_vertex_count[count] = dense_candidate

    additional_seed_limit = (
        0
        if rule.cover_search_level == 0
        else 1
        if rule.cover_search_level == 1
        else 3
    )
    additional_seeds = [
        candidate
        for _, candidate in sorted(
            seed_by_vertex_count.items(),
            key=lambda entry: entry[1].area,
        )
        if candidate is not best
    ][:additional_seed_limit]
    refinement_seeds = [
        best,
        *additional_seeds,
    ]

    refined = [
        refined_candidate
        for seed in refinement_seeds
        for refined_candidate in [
            _refine_equilateral_cover_area(
                seed,
                source,
                target_edge,
                required_area,
                maximum_iterations=(
                    4
                    if rule.cover_search_level == 0
                    else 10
                    if rule.cover_search_level == 1
                    else None
                ),
            )
        ]
        if (
            refined_candidate.is_valid
            and refined_candidate.buffer(0.05).covers(source)
            and refined_candidate.area + 0.01 >= required_area
            and _edge_spacing_meets(_metrics(refined_candidate), rule.min_side_km)
            and _maximum_turn_angle_degrees(refined_candidate) <= 150.0
        )
    ]
    return min(
        refined,
        key=lambda item: (
            item.area,
            item.boundary.hausdorff_distance(source.boundary),
            _maximum_turn_angle_degrees(item),
        ),
    )


def _regular_equal_edge_chain(
    first: tuple[float, float],
    last: tuple[float, float],
    edge_count: int,
    target_edge_m: float,
    side: int,
) -> list[tuple[float, float]] | None:
    """Join fixed endpoints with a regular chain of exact-length edges."""

    if edge_count < 2 or target_edge_m <= 0 or side not in {-1, 1}:
        return None
    delta_x = last[0] - first[0]
    delta_y = last[1] - first[1]
    chord = math.hypot(delta_x, delta_y)
    maximum_chord = edge_count * target_edge_m
    if chord > maximum_chord + 1e-6:
        return None

    ratio = min(float(edge_count), chord / target_edge_m)
    if maximum_chord - chord <= 1e-7:
        step_angle = 0.0
    else:
        low = 0.0
        high = 2.0 * math.pi / edge_count * (1.0 - 1e-12)
        for _ in range(72):
            middle = (low + high) / 2.0
            value = math.sin(edge_count * middle / 2.0) / math.sin(middle / 2.0)
            if value > ratio:
                low = middle
            else:
                high = middle
        step_angle = (low + high) / 2.0

    base_angle = math.atan2(delta_y, delta_x)
    result = [first]
    x, y = first
    for index in range(edge_count):
        direction = base_angle + side * (
            -(edge_count - 1) * step_angle / 2.0 + index * step_angle
        )
        x += target_edge_m * math.cos(direction)
        y += target_edge_m * math.sin(direction)
        result.append((x, y))
    # Use the fixed endpoint to avoid accumulating floating-point drift. The
    # bisection above keeps the final replacement edge at the target length.
    result[-1] = last
    return result


def _refine_equilateral_cover_area(
    candidate: Polygon,
    source: BaseGeometry,
    target_edge_m: float,
    required_area_m2: float,
    *,
    maximum_iterations: int | None = None,
) -> Polygon:
    """Reduce area with exact-link local replacements until locally minimal.

    Every move replaces a consecutive run of equal edges with another regular
    equal-edge chain sharing the same endpoints. Consequently polygon closure
    and every edge length remain exact. Only valid, no-spike replacements that
    still cover the complete source are accepted.
    """

    current = orient(candidate, sign=1.0)
    vertex_count = len(current.exterior.coords) - 1
    if vertex_count < 5:
        return current

    maximum_window = min(36, vertex_count - 2)
    iteration_limit = min(32, max(8, vertex_count // 2))
    if maximum_iterations is not None:
        iteration_limit = min(
            iteration_limit,
            max(1, maximum_iterations),
        )
    minimum_improvement_m2 = 1_000.0

    for _ in range(iteration_limit):
        points = list(current.exterior.coords)[:-1]
        count = len(points)
        best = current
        for window in range(2, min(maximum_window, count - 2) + 1):
            for start in range(count):
                rotated = points[start:] + points[:start]
                first = rotated[0]
                last = rotated[window]
                for side in (-1, 1):
                    chain = _regular_equal_edge_chain(
                        first,
                        last,
                        window,
                        target_edge_m,
                        side,
                    )
                    if chain is None:
                        continue
                    trial = Polygon(chain[:-1] + rotated[window:])
                    if trial.area >= best.area - minimum_improvement_m2:
                        continue
                    if trial.area + 0.01 < required_area_m2:
                        continue
                    if (
                        not trial.is_valid
                        or trial.is_empty
                        or _maximum_turn_angle_degrees(trial) > 150.0 + 1e-7
                    ):
                        continue
                    if not trial.buffer(0.05).covers(source):
                        continue
                    best = orient(trial, sign=1.0)
        if best is current:
            break
        current = best
    return current


def _v21_style_guides(
    source: Polygon | MultiPolygon,
    rule: RuleConfig,
    *,
    force_single: bool,
    extra_m: float,
) -> list[Polygon]:
    """Recreate v2.1's close-cover candidates without its loose edge test."""

    required_area = _required_area_m2(rule)
    target_edge = rule.min_side_km * 1000.0
    base = _minimum_uniform_cover(
        source,
        required_area=required_area,
        force_single=force_single,
        extra_m=extra_m,
    )
    candidates: list[tuple[BaseGeometry, bool]] = [(base, False)]
    if isinstance(base, Polygon):
        candidates.extend(
            (candidate, True)
            for candidate in _tight_resampled_candidates(base, source, target_edge)
        )

    for factor in (0.03, 0.06, 0.10, 0.16, 0.24, 0.32):
        tolerance = target_edge * factor
        candidate = base.buffer(
            tolerance,
            quad_segs=2,
            join_style="round",
        ).simplify(
            tolerance * 0.9,
            preserve_topology=True,
        )
        try:
            candidate = _remove_holes(_polygonal(candidate, 0))
        except GeometryRuleError:
            continue
        if force_single and isinstance(candidate, MultiPolygon):
            continue
        candidates.append((candidate, False))

    candidates.append(
        (
            _expanded_oriented_rectangle(
                source,
                rule,
                square=False,
                extra_m=extra_m,
            ),
            False,
        )
    )

    guides: list[Polygon] = []
    for candidate, already_spaced in candidates:
        cleaned = (
            candidate
            if already_spaced
            else _clean_short_edges(
                candidate,
                source,
                target_edge,
                allow_outward_intersections=True,
            )
        )
        spaced = _subdivide_edges_to_target(cleaned, target_edge)
        if not isinstance(spaced, Polygon):
            continue
        if (
            spaced.is_valid
            and spaced.buffer(0.02).covers(source)
            and spaced.area + 0.01 >= required_area
        ):
            guides.append(orient(spaced, sign=1.0))
    return guides


def _smooth_equilateral_candidates(
    guide: Polygon,
    source: BaseGeometry,
    target_edge_m: float,
    required_area_m2: float,
    *,
    phase_count: int = 24,
) -> list[Polygon]:
    """Fit exact-length closed edges around a v2.1-style boundary."""

    results = _marching_equilateral_candidates(
        guide,
        source,
        target_edge_m,
        required_area_m2,
        phase_count=phase_count,
    )
    margin_factors = (0.0, 0.005, 0.01, 0.02, 0.04, 0.08, 0.12, 0.18, 0.25, 0.35, 0.50)
    for margin_factor in margin_factors:
        margin = target_edge_m * margin_factor
        outer = (
            guide
            if margin <= 0
            else guide.buffer(margin, quad_segs=4, join_style="round")
        )
        if not isinstance(outer, Polygon):
            continue
        outer = orient(outer, sign=1.0)
        ring = LineString(outer.exterior.coords)
        estimated_count = max(4, round(ring.length / target_edge_m))
        counts = sorted(
            {
                max(4, estimated_count + offset)
                for offset in (-3, -2, -1, 0, 1, 2, 3, 4)
            },
            key=lambda count: abs(count - estimated_count),
        )
        found_at_margin: list[Polygon] = []
        for count in counts:
            maximum_area = (
                count
                * target_edge_m
                * target_edge_m
                / (4.0 * math.tan(math.pi / count))
            )
            if maximum_area + 0.01 < required_area_m2:
                continue
            step = ring.length / count
            for phase_index in range(phase_count):
                phase = phase_index / phase_count
                samples = [
                    ring.interpolate(((index + phase) * step) % ring.length).coords[0]
                    for index in range(count)
                ]
                candidate = _equilateral_polygon_from_samples(
                    samples,
                    target_edge_m,
                )
                if candidate is None:
                    continue
                if (
                    candidate.is_valid
                    and candidate.buffer(0.05).covers(source)
                    and candidate.area + 0.01 >= required_area_m2
                    and _maximum_turn_angle_degrees(candidate) <= 150.0
                ):
                    found_at_margin.append(candidate)
        if found_at_margin:
            results.extend(found_at_margin)
            # The first successful margin is the closest outward offset for
            # this guide. Larger offsets cannot improve boundary fit.
            break
    return results


class _BoundaryRing:
    """Metric polygon ring with exact circle/segment stepping."""

    def __init__(self, polygon: Polygon):
        self.coordinates = list(orient(polygon, sign=1.0).exterior.coords)
        self.segment_lengths = [
            math.hypot(
                second[0] - first[0],
                second[1] - first[1],
            )
            for first, second in zip(self.coordinates, self.coordinates[1:])
        ]
        self.cumulative = [0.0]
        for length in self.segment_lengths:
            self.cumulative.append(self.cumulative[-1] + length)
        self.length = self.cumulative[-1]

    def point_at(self, distance: float) -> tuple[float, float]:
        position = distance % self.length
        index = min(
            len(self.segment_lengths) - 1,
            max(0, bisect_right(self.cumulative, position) - 1),
        )
        segment_length = self.segment_lengths[index]
        if segment_length <= 1e-12:
            return self.coordinates[index]
        fraction = (position - self.cumulative[index]) / segment_length
        first = self.coordinates[index]
        second = self.coordinates[index + 1]
        return (
            first[0] + (second[0] - first[0]) * fraction,
            first[1] + (second[1] - first[1]) * fraction,
        )

    def next_at_distance(
        self,
        current_distance: float,
        radius: float,
        limit_distance: float,
    ) -> float | None:
        centre = self.point_at(current_distance)
        current_mod = current_distance % self.length
        index = min(
            len(self.segment_lengths) - 1,
            max(0, bisect_right(self.cumulative, current_mod) - 1),
        )
        cycle_start = current_distance - current_mod
        segment_start_distance = current_distance
        segment_start = centre
        segment_end_distance = cycle_start + self.cumulative[index + 1]
        if segment_end_distance <= current_distance + 1e-9:
            segment_end_distance += self.length

        for _ in range(len(self.segment_lengths) + 1):
            usable_end_distance = min(segment_end_distance, limit_distance)
            segment_end = self.point_at(usable_end_distance)
            hit = _circle_segment_forward_hit(
                centre,
                radius,
                segment_start,
                segment_end,
                segment_start_distance,
                usable_end_distance,
                current_distance,
            )
            if hit is not None:
                return hit
            if segment_end_distance >= limit_distance - 1e-9:
                return None
            index = (index + 1) % len(self.segment_lengths)
            segment_start_distance = segment_end_distance
            segment_start = self.coordinates[index]
            segment_end_distance += self.segment_lengths[index]
        return None


def _circle_segment_forward_hit(
    centre: tuple[float, float],
    radius: float,
    first: tuple[float, float],
    second: tuple[float, float],
    first_distance: float,
    second_distance: float,
    current_distance: float,
) -> float | None:
    delta_x = second[0] - first[0]
    delta_y = second[1] - first[1]
    length_squared = delta_x * delta_x + delta_y * delta_y
    if length_squared <= 1e-16:
        return None
    offset_x = first[0] - centre[0]
    offset_y = first[1] - centre[1]
    linear = 2.0 * (offset_x * delta_x + offset_y * delta_y)
    constant = offset_x * offset_x + offset_y * offset_y - radius * radius
    discriminant = linear * linear - 4.0 * length_squared * constant
    if discriminant < -1e-8:
        return None
    root = math.sqrt(max(0.0, discriminant))
    candidates = sorted(
        (
            (-linear - root) / (2.0 * length_squared),
            (-linear + root) / (2.0 * length_squared),
        )
    )
    for fraction in candidates:
        if -1e-10 <= fraction <= 1.0 + 1e-10:
            fraction = min(1.0, max(0.0, fraction))
            distance = first_distance + (
                second_distance - first_distance
            ) * fraction
            if distance > current_distance + 1e-7:
                return distance
    return None


def _march_equal_chords(
    ring: _BoundaryRing,
    start_distance: float,
    count: int,
    target_edge_m: float,
) -> tuple[list[tuple[float, float]], float] | None:
    end_limit = start_distance + ring.length - 1e-6
    current_distance = start_distance
    points = [ring.point_at(start_distance)]
    for _ in range(count - 1):
        next_distance = ring.next_at_distance(
            current_distance,
            target_edge_m,
            end_limit,
        )
        if next_distance is None:
            return None
        points.append(ring.point_at(next_distance))
        current_distance = next_distance
    closure_distance = math.hypot(
        points[-1][0] - points[0][0],
        points[-1][1] - points[0][1],
    )
    return points, closure_distance - target_edge_m


def _marching_equilateral_candidates(
    guide: Polygon,
    source: BaseGeometry,
    target_edge_m: float,
    required_area_m2: float,
    *,
    phase_count: int = 24,
    count_offset_start: int = -8,
    count_offset_end: int = 2,
    allow_closure_repair: bool = False,
) -> list[Polygon]:
    results: list[Polygon] = []
    margin_factors = (
        0.0,
        0.002,
        0.005,
        0.01,
        0.02,
        0.04,
        0.07,
        0.10,
        0.15,
        0.22,
        0.30,
    )
    for margin_factor in margin_factors:
        margin = target_edge_m * margin_factor
        outer = (
            guide
            if margin <= 0
            else guide.buffer(margin, quad_segs=4, join_style="round")
        )
        if not isinstance(outer, Polygon):
            continue
        ring = _BoundaryRing(outer)
        if ring.length <= 3.0 * target_edge_m:
            continue
        estimated_count = max(4, math.floor(ring.length / target_edge_m))
        counts = sorted(
            {
                max(4, estimated_count + offset)
                for offset in range(count_offset_start, count_offset_end + 1)
            },
            reverse=True,
        )
        found_at_margin: list[Polygon] = []
        for count in counts:
            maximum_area = (
                count
                * target_edge_m
                * target_edge_m
                / (4.0 * math.tan(math.pi / count))
            )
            if maximum_area + 0.01 < required_area_m2:
                continue
            samples: list[
                tuple[float, tuple[list[tuple[float, float]], float] | None]
            ] = []
            for phase_index in range(phase_count + 1):
                phase_distance = ring.length * phase_index / phase_count
                samples.append(
                    (
                        phase_distance,
                        _march_equal_chords(
                            ring,
                            phase_distance,
                            count,
                            target_edge_m,
                        ),
                    )
                )
            candidate_point_sets: list[list[tuple[float, float]]] = []
            for _, result in samples:
                if result is not None and abs(result[1]) <= 1e-7:
                    candidate_point_sets.append(result[0])
            for (low_phase, low_result), (high_phase, high_result) in zip(
                samples,
                samples[1:],
            ):
                if low_result is None or high_result is None:
                    continue
                low_error = low_result[1]
                high_error = high_result[1]
                if low_error == 0 or high_error == 0 or low_error * high_error > 0:
                    continue
                best_points: list[tuple[float, float]] | None = None
                for _ in range(55):
                    middle_phase = (low_phase + high_phase) / 2.0
                    middle_result = _march_equal_chords(
                        ring,
                        middle_phase,
                        count,
                        target_edge_m,
                    )
                    if middle_result is None:
                        best_points = None
                        break
                    middle_points, middle_error = middle_result
                    best_points = middle_points
                    if abs(middle_error) <= 1e-8:
                        break
                    if low_error * middle_error <= 0:
                        high_phase = middle_phase
                        high_error = middle_error
                    else:
                        low_phase = middle_phase
                        low_error = middle_error
                if best_points is not None:
                    candidate_point_sets.append(best_points)

            for points in candidate_point_sets:
                candidate = orient(Polygon(points), sign=1.0)
                if not candidate.is_valid or candidate.is_empty:
                    continue
                metrics = _metrics(candidate)
                exact_edges = (
                    abs(metrics.min_edge_km * 1000.0 - target_edge_m) <= 0.01
                    and abs(metrics.max_edge_km * 1000.0 - target_edge_m) <= 0.01
                )
                repairable_edges = (
                    allow_closure_repair
                    and metrics.min_edge_km * 1000.0 >= target_edge_m * 0.35
                    and metrics.max_edge_km * 1000.0 <= target_edge_m * 1.65
                )
                if (
                    candidate.buffer(0.05).covers(source)
                    and candidate.area + 0.01 >= required_area_m2
                    and (exact_edges or repairable_edges)
                    and _maximum_turn_angle_degrees(candidate) <= 150.0
                ):
                    found_at_margin.append(candidate)
        if found_at_margin:
            results.extend(found_at_margin)
            break
    return results


def _equilateral_polygon_from_samples(
    samples: Sequence[tuple[float, float]],
    target_edge_m: float,
) -> Polygon | None:
    """Close sampled edge directions while every constructed edge stays exact."""

    count = len(samples)
    if count < 3:
        return None
    angles = [
        math.atan2(
            samples[(index + 1) % count][1] - point[1],
            samples[(index + 1) % count][0] - point[0],
        )
        for index, point in enumerate(samples)
    ]
    original_angles = list(angles)

    for _ in range(120):
        residual_x = sum(math.cos(angle) for angle in angles)
        residual_y = sum(math.sin(angle) for angle in angles)
        residual = math.hypot(residual_x, residual_y)
        if residual <= 1e-12:
            break
        sum_sin_sq = sum(math.sin(angle) ** 2 for angle in angles)
        sum_cos_sq = sum(math.cos(angle) ** 2 for angle in angles)
        negative_sin_cos = -sum(
            math.sin(angle) * math.cos(angle) for angle in angles
        )
        determinant = (
            sum_sin_sq * sum_cos_sq - negative_sin_cos * negative_sin_cos
        )
        if abs(determinant) <= 1e-14:
            return None
        lambda_x = (
            sum_cos_sq * residual_x - negative_sin_cos * residual_y
        ) / determinant
        lambda_y = (
            -negative_sin_cos * residual_x + sum_sin_sq * residual_y
        ) / determinant
        corrections = [
            math.sin(angle) * lambda_x - math.cos(angle) * lambda_y
            for angle in angles
        ]
        largest = max(abs(value) for value in corrections)
        scale = min(1.0, 0.30 / largest) if largest > 0 else 1.0
        current_residual = residual
        improved = False
        for damping in (scale, scale * 0.5, scale * 0.25, scale * 0.1):
            trial = [
                angle + correction * damping
                for angle, correction in zip(angles, corrections)
            ]
            trial_residual = math.hypot(
                sum(math.cos(angle) for angle in trial),
                sum(math.sin(angle) for angle in trial),
            )
            if trial_residual < current_residual:
                angles = trial
                improved = True
                break
        if not improved:
            return None
    else:
        return None

    if math.hypot(
        sum(math.cos(angle) for angle in angles),
        sum(math.sin(angle) for angle in angles),
    ) > 1e-9:
        return None
    if max(
        abs(_wrapped_angle(angle - original))
        for angle, original in zip(angles, original_angles)
    ) > math.radians(55.0):
        return None

    constructed: list[tuple[float, float]] = [(0.0, 0.0)]
    for angle in angles[:-1]:
        previous = constructed[-1]
        constructed.append(
            (
                previous[0] + target_edge_m * math.cos(angle),
                previous[1] + target_edge_m * math.sin(angle),
            )
        )

    sample_centre_x = sum(point[0] for point in samples) / count
    sample_centre_y = sum(point[1] for point in samples) / count
    built_centre_x = sum(point[0] for point in constructed) / count
    built_centre_y = sum(point[1] for point in constructed) / count
    alignment_dot = 0.0
    alignment_cross = 0.0
    for built, sample in zip(constructed, samples):
        built_x = built[0] - built_centre_x
        built_y = built[1] - built_centre_y
        sample_x = sample[0] - sample_centre_x
        sample_y = sample[1] - sample_centre_y
        alignment_dot += built_x * sample_x + built_y * sample_y
        alignment_cross += built_x * sample_y - built_y * sample_x
    rotation = math.atan2(alignment_cross, alignment_dot)
    cosine = math.cos(rotation)
    sine = math.sin(rotation)
    aligned = [
        (
            sample_centre_x
            + cosine * (point[0] - built_centre_x)
            - sine * (point[1] - built_centre_y),
            sample_centre_y
            + sine * (point[0] - built_centre_x)
            + cosine * (point[1] - built_centre_y),
        )
        for point in constructed
    ]
    candidate = Polygon(aligned)
    return orient(candidate, sign=1.0) if candidate.is_valid else candidate


def _wrapped_angle(value: float) -> float:
    return (value + math.pi) % (2.0 * math.pi) - math.pi


def _maximum_turn_angle_degrees(geometry: Polygon) -> float:
    turns = _turn_angles_degrees(geometry)
    return max(turns, default=180.0)


def _turn_angles_degrees(geometry: Polygon) -> list[float]:
    """Absolute direction changes at exterior vertices, in degrees."""

    points = list(geometry.exterior.coords)[:-1]
    if len(points) < 3:
        return []
    turns: list[float] = []
    for index, point in enumerate(points):
        previous = points[index - 1]
        following = points[(index + 1) % len(points)]
        incoming = math.atan2(
            point[1] - previous[1],
            point[0] - previous[0],
        )
        outgoing = math.atan2(
            following[1] - point[1],
            following[0] - point[0],
        )
        turns.append(
            abs(
                math.degrees(
                    _wrapped_angle(outgoing - incoming)
                )
            )
        )
    return turns


def _effective_corner_count(
    geometry: Polygon,
    minimum_turn_degrees: float = _MINIMUM_EFFECTIVE_CORNER_TURN_DEGREES,
) -> int:
    """Count material corners, excluding near-collinear padding vertices."""

    return sum(
        turn + 1e-9 >= minimum_turn_degrees
        for turn in _turn_angles_degrees(geometry)
    )


def _orthogonal_oriented_frame(
    geometry: BaseGeometry,
) -> tuple[
    Point,
    tuple[float, float],
    tuple[float, float],
    float,
    float,
]:
    """Return a numerically stable orthogonal frame around a geometry.

    GEOS can return a visibly non-orthogonal minimum rectangle for an
    extremely thin polygon located at large coordinate values. We only use
    its longest direction, construct the second direction as an exact
    perpendicular, and remeasure the source hull in that frame.
    """

    hull = geometry.convex_hull
    if isinstance(hull, Point):
        return hull, (1.0, 0.0), (0.0, 1.0), 0.0, 0.0

    rectangle = hull.minimum_rotated_rectangle
    if isinstance(rectangle, Polygon):
        frame_points = list(rectangle.exterior.coords)[:-1]
    elif isinstance(rectangle, LineString):
        frame_points = list(rectangle.coords)
    else:
        frame_points = []

    direction = (1.0, 0.0)
    longest = 0.0
    if len(frame_points) >= 2:
        segment_count = (
            len(frame_points)
            if isinstance(rectangle, Polygon)
            else len(frame_points) - 1
        )
        for index in range(segment_count):
            first = frame_points[index]
            second = frame_points[
                (index + 1) % len(frame_points)
            ]
            dx = second[0] - first[0]
            dy = second[1] - first[1]
            length = math.hypot(dx, dy)
            if length > longest:
                longest = length
                direction = (dx / length, dy / length)

    unit_1 = direction
    unit_2 = (-unit_1[1], unit_1[0])
    if isinstance(hull, Polygon):
        support_points = list(hull.exterior.coords)[:-1]
    elif isinstance(hull, LineString):
        support_points = list(hull.coords)
    else:
        support_points = []
    if not support_points:
        representative = geometry.representative_point()
        return (
            representative,
            unit_1,
            unit_2,
            0.0,
            0.0,
        )

    anchor_x, anchor_y = support_points[0]
    projection_1 = [
        (x - anchor_x) * unit_1[0]
        + (y - anchor_y) * unit_1[1]
        for x, y in support_points
    ]
    projection_2 = [
        (x - anchor_x) * unit_2[0]
        + (y - anchor_y) * unit_2[1]
        for x, y in support_points
    ]
    minimum_1 = min(projection_1)
    maximum_1 = max(projection_1)
    minimum_2 = min(projection_2)
    maximum_2 = max(projection_2)
    middle_1 = (minimum_1 + maximum_1) / 2.0
    middle_2 = (minimum_2 + maximum_2) / 2.0
    centre = Point(
        anchor_x
        + unit_1[0] * middle_1
        + unit_2[0] * middle_2,
        anchor_y
        + unit_1[1] * middle_1
        + unit_2[1] * middle_2,
    )
    return (
        centre,
        unit_1,
        unit_2,
        maximum_1 - minimum_1,
        maximum_2 - minimum_2,
    )


def _exact_rectangle_cover(
    geometry: BaseGeometry,
    rule: RuleConfig,
    *,
    extra_m: float,
) -> Polygon:
    """Safe no-spike fallback with each rectangle side split into exact edges."""

    target_edge_m = rule.min_side_km * 1000.0
    if target_edge_m <= 0:
        return _expanded_oriented_rectangle(
            geometry,
            rule,
            square=False,
            extra_m=extra_m,
        )
    if isinstance(geometry, Point):
        centre = geometry
        raw_width = raw_height = 2.0 * extra_m
        unit_1 = (1.0, 0.0)
        unit_2 = (0.0, 1.0)
    else:
        (
            centre,
            unit_1,
            unit_2,
            raw_width,
            raw_height,
        ) = _orthogonal_oriented_frame(
            geometry,
        )
        raw_width += 2.0 * extra_m
        raw_height += 2.0 * extra_m

    minimum_count_1 = max(1, math.ceil(raw_width / target_edge_m - 1e-12))
    minimum_count_2 = max(1, math.ceil(raw_height / target_edge_m - 1e-12))
    required_cells = max(
        1,
        math.ceil(
            (
                rule.min_area_km2 * 1_000_000.0
                / (target_edge_m * target_edge_m)
            )
            - 1e-12
        ),
    )
    options: list[tuple[int, float, int, int]] = []
    search_limit = max(
        minimum_count_1,
        required_cells,
        math.ceil(required_cells / minimum_count_2),
    )
    for count_1 in range(minimum_count_1, search_limit + 1):
        count_2 = max(
            minimum_count_2,
            math.ceil(required_cells / count_1),
        )
        cell_count = count_1 * count_2
        expansion = (
            count_1 * target_edge_m - raw_width
            + count_2 * target_edge_m
            - raw_height
        )
        options.append((cell_count, expansion, count_1, count_2))
    _, _, count_1, count_2 = min(options)
    width = count_1 * target_edge_m
    height = count_2 * target_edge_m

    for _ in range(8):
        half_1 = (unit_1[0] * width / 2.0, unit_1[1] * width / 2.0)
        half_2 = (unit_2[0] * height / 2.0, unit_2[1] * height / 2.0)
        rectangle = Polygon(
            [
                (centre.x - half_1[0] - half_2[0], centre.y - half_1[1] - half_2[1]),
                (centre.x + half_1[0] - half_2[0], centre.y + half_1[1] - half_2[1]),
                (centre.x + half_1[0] + half_2[0], centre.y + half_1[1] + half_2[1]),
                (centre.x - half_1[0] + half_2[0], centre.y - half_1[1] + half_2[1]),
            ]
        )
        candidate = _subdivide_edges_to_target(rectangle, target_edge_m)
        if isinstance(candidate, Polygon) and candidate.buffer(0.05).covers(geometry):
            return orient(candidate, sign=1.0)
        width += target_edge_m
        height += target_edge_m
    raise GeometryRuleError("无法生成严格等边矩形覆盖面")


def _minimum_uniform_cover(
    source: Polygon | MultiPolygon,
    *,
    required_area: float,
    force_single: bool,
    extra_m: float,
) -> Polygon | MultiPolygon:
    def qualifies(candidate: BaseGeometry) -> bool:
        return (
            candidate.area + 0.01 >= required_area
            and (not force_single or isinstance(candidate, Polygon))
        )

    if qualifies(source) and extra_m <= 0:
        return source
    low = 0.0
    high = max(1.0, extra_m)
    for _ in range(80):
        candidate = source.buffer(high, quad_segs=6, join_style="round")
        if qualifies(candidate):
            break
        high *= 2.0
    else:
        raise GeometryRuleError("无法生成满足面积和融合要求的贴边覆盖面")
    for _ in range(48):
        middle = (low + high) / 2.0
        candidate = source.buffer(middle, quad_segs=6, join_style="round")
        if qualifies(candidate):
            high = middle
        else:
            low = middle
    distance = high + max(extra_m, 0.01)
    return _remove_holes(
        _polygonal(source.buffer(distance, quad_segs=6, join_style="round"), 0)
    )


def _tight_resampled_candidates(
    base: Polygon,
    source: BaseGeometry,
    target_edge_m: float,
) -> list[Polygon]:
    results: list[Polygon] = []
    distances = [0.0] + [
        target_edge_m * factor
        for factor in (0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5)
    ]
    for distance in distances:
        outer = (
            base
            if distance <= 0
            else base.buffer(distance, quad_segs=4, join_style="round")
        )
        if not isinstance(outer, Polygon):
            continue
        ring = LineString(outer.exterior.coords)
        count = max(4, math.floor(ring.length / target_edge_m))
        step = ring.length / count
        for phase_index in range(24):
            phase = phase_index / 24.0
            points = [
                ring.interpolate(((index + phase) * step) % ring.length).coords[0]
                for index in range(count)
            ]
            candidate = Polygon(points)
            if (
                candidate.is_valid
                and not candidate.is_empty
                and candidate.buffer(0.02).covers(source)
            ):
                results.append(candidate)
    return results


def _subdivide_edges_to_target(
    geometry: Polygon | MultiPolygon,
    target_edge_m: float,
) -> Polygon | MultiPolygon:
    if target_edge_m <= 0:
        return geometry
    if isinstance(geometry, MultiPolygon):
        return MultiPolygon(
            [
                _subdivide_edges_to_target(part, target_edge_m)
                for part in geometry.geoms
                if isinstance(part, Polygon)
            ]
        )
    points = list(geometry.exterior.coords)[:-1]
    subdivided: list[tuple[float, float]] = []
    for first, second in zip(points, points[1:] + points[:1]):
        distance = math.hypot(second[0] - first[0], second[1] - first[1])
        parts = max(1, round(distance / target_edge_m))
        subdivided.extend(
            [
                (
                    first[0] + (second[0] - first[0]) * index / parts,
                    first[1] + (second[1] - first[1]) * index / parts,
                )
                for index in range(parts)
            ]
        )
    return Polygon(subdivided)


def _clean_short_edges(
    geometry: Polygon | MultiPolygon,
    source: BaseGeometry,
    required_edge_m: float,
    *,
    allow_outward_intersections: bool = True,
) -> Polygon | MultiPolygon:
    if required_edge_m <= 0:
        return geometry
    if isinstance(geometry, MultiPolygon):
        cleaned_parts = [
            _clean_short_edges(
                part,
                source.intersection(part),
                required_edge_m,
                allow_outward_intersections=allow_outward_intersections,
            )
            for part in geometry.geoms
        ]
        merged = unary_union(cleaned_parts)
        return _polygonal(merged, 0)

    current = geometry
    for _ in range(max(12, len(current.exterior.coords) * 2)):
        points = list(current.exterior.coords)[:-1]
        if len(points) <= 3:
            break
        lengths = [
            math.hypot(
                points[(index + 1) % len(points)][0] - point[0],
                points[(index + 1) % len(points)][1] - point[1],
            )
            for index, point in enumerate(points)
        ]
        if min(lengths, default=math.inf) > required_edge_m + 0.25:
            break
        changed = False
        for edge_index in sorted(range(len(points)), key=lambda value: lengths[value]):
            if lengths[edge_index] > required_edge_m + 0.25:
                break
            for vertex_index in (edge_index, (edge_index + 1) % len(points)):
                candidate_points = [
                    point for index, point in enumerate(points) if index != vertex_index
                ]
                candidate = Polygon(candidate_points)
                if (
                    candidate.is_valid
                    and not candidate.is_empty
                    and candidate.buffer(0.002).covers(source)
                ):
                    current = candidate
                    changed = True
                    break
            if changed:
                break
            if not allow_outward_intersections:
                continue
            rotated = points[edge_index - 1 :] + points[: edge_index - 1]
            if len(rotated) < 4:
                continue
            intersection = _line_intersection(rotated[0], rotated[1], rotated[2], rotated[3])
            if intersection is None:
                continue
            if (
                math.hypot(intersection[0] - rotated[1][0], intersection[1] - rotated[1][1])
                > required_edge_m * 3.0
            ):
                continue
            candidate_points = [rotated[0], intersection] + rotated[3:]
            candidate = Polygon(candidate_points)
            if not candidate.is_valid or candidate.is_empty:
                continue
            if candidate.buffer(0.002).covers(source):
                current = candidate
                changed = True
                break
        if not changed:
            break
    return current


def _line_intersection(
    first_a: tuple[float, float],
    first_b: tuple[float, float],
    second_a: tuple[float, float],
    second_b: tuple[float, float],
) -> tuple[float, float] | None:
    x1, y1 = first_a
    x2, y2 = first_b
    x3, y3 = second_a
    x4, y4 = second_b
    denominator = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denominator) < 1e-9:
        return None
    determinant_1 = x1 * y2 - y1 * x2
    determinant_2 = x3 * y4 - y3 * x4
    return (
        (determinant_1 * (x3 - x4) - (x1 - x2) * determinant_2) / denominator,
        (determinant_1 * (y3 - y4) - (y1 - y2) * determinant_2) / denominator,
    )


def _expanded_oriented_rectangle(
    geometry: BaseGeometry,
    rule: RuleConfig,
    *,
    square: bool,
    extra_m: float,
) -> Polygon:
    safety = 0.0
    required_edge = rule.min_side_km * 1000.0 + safety
    required_area = _required_area_m2(rule)

    if isinstance(geometry, Point):
        centre_x, centre_y = geometry.x, geometry.y
        side = max(required_edge, math.sqrt(required_area) + safety)
        side += 2.0 * extra_m
        return box(
            centre_x - side / 2.0,
            centre_y - side / 2.0,
            centre_x + side / 2.0,
            centre_y + side / 2.0,
        )

    (
        centre,
        unit_1,
        unit_2,
        length_1,
        length_2,
    ) = _orthogonal_oriented_frame(geometry)

    width = max(length_1, required_edge)
    height = max(length_2, required_edge)
    if square:
        side = max(width, height, math.sqrt(required_area) + safety)
        width = height = side
    elif width * height <= required_area:
        # Add equal outward width/height. This is the smallest symmetric
        # expansion of the oriented cover satisfying the area threshold.
        delta = (
            -((width + height))
            + math.sqrt((width + height) ** 2 + 4.0 * (required_area - width * height))
        ) / 2.0
        width += delta + safety
        height += delta + safety
    width += 2.0 * extra_m
    height += 2.0 * extra_m

    half_1 = (unit_1[0] * width / 2.0, unit_1[1] * width / 2.0)
    half_2 = (unit_2[0] * height / 2.0, unit_2[1] * height / 2.0)
    result = Polygon(
        [
            (centre.x - half_1[0] - half_2[0], centre.y - half_1[1] - half_2[1]),
            (centre.x + half_1[0] - half_2[0], centre.y + half_1[1] - half_2[1]),
            (centre.x + half_1[0] + half_2[0], centre.y + half_1[1] + half_2[1]),
            (centre.x - half_1[0] + half_2[0], centre.y - half_1[1] + half_2[1]),
        ]
    )
    if not result.buffer(0.002).covers(geometry):
        # Floating point and degenerate MRR safety: grow equally until covered.
        result = result.buffer(max(0.01, safety), join_style="mitre")
    return result


def _minimum_buffer(geometry: BaseGeometry, rule: RuleConfig) -> float:
    before = _metrics(geometry)
    required_area = _required_area_m2(rule)
    if before.area_km2 >= rule.min_area_km2 and before.min_edge_km >= rule.min_side_km:
        return 0.0
    low = 0.0
    high = max(1.0, rule.min_side_km * 250.0, math.sqrt(max(required_area, 1.0)) * 0.05)
    for _ in range(80):
        candidate = geometry.buffer(high, quad_segs=8, join_style="round")
        if candidate.area >= required_area:
            break
        high *= 2.0
    for _ in range(48):
        middle = (low + high) / 2.0
        candidate = geometry.buffer(middle, quad_segs=8, join_style="round")
        if candidate.area >= required_area:
            high = middle
        else:
            low = middle
    return high + 0.001


def _fusion_groups(
    source_crs: CRS,
    prepared: Sequence[BaseGeometry],
    provisional: Sequence[BaseGeometry],
    reports: Sequence[FeatureReport],
    rule: RuleConfig,
) -> list[list[int]]:
    total = len(prepared)
    if not rule.merge_nearby or total < 2:
        return [[index] for index in range(total)]
    parents = list(range(total))

    def find(value: int) -> int:
        while parents[value] != value:
            parents[value] = parents[parents[value]]
            value = parents[value]
        return value

    def union(first: int, second: int) -> None:
        root_first = find(first)
        root_second = find(second)
        if root_first != root_second:
            parents[root_second] = root_first

    max_distance_m = rule.merge_distance_km * 1000.0
    for first in range(total):
        for second in range(first + 1, total):
            if rule.merge_only_small:
                threshold = rule.min_area_km2
                first_small = (
                    reports[first].before.area_km2 < threshold
                    or isinstance(prepared[first], (Point, MultiPoint))
                )
                second_small = (
                    reports[second].before.area_km2 < threshold
                    or isinstance(prepared[second], (Point, MultiPoint))
                )
                if not (first_small and second_small):
                    continue
            pair = unary_union([prepared[first], prepared[second]])
            projector = _LocalProjector(source_crs, pair)
            distance = projector.to_metric(provisional[first]).distance(
                projector.to_metric(provisional[second])
            )
            if distance <= max_distance_m + 0.01:
                union(first, second)

    grouped: dict[int, list[int]] = {}
    for index in range(total):
        grouped.setdefault(find(index), []).append(index)
    return sorted(grouped.values(), key=lambda values: min(values))


def _prepare_input_geometry(
    geometry: BaseGeometry,
    repair_invalid: bool,
    feature_index: int,
) -> tuple[BaseGeometry, bool]:
    geometry = force_2d(geometry)
    if geometry.is_empty:
        raise GeometryRuleError(f"第 {feature_index} 个要素几何为空")
    if isinstance(geometry, (Point, MultiPoint)):
        return geometry, False
    return _prepare_polygon(geometry, repair_invalid, feature_index)


def _prepare_polygon(
    geometry: BaseGeometry,
    repair_invalid: bool,
    feature_index: int,
) -> tuple[BaseGeometry, bool]:
    repaired = False
    if not geometry.is_valid:
        if not repair_invalid:
            raise GeometryRuleError(f"第 {feature_index} 个要素几何无效，请开启自动修复")
        geometry = make_valid(geometry)
        repaired = True
    polygon = _polygonal(geometry, feature_index)
    if not polygon.is_valid:
        polygon = _polygonal(polygon.buffer(0), feature_index)
        repaired = True
    return polygon, repaired


def _polygonal(geometry: BaseGeometry, feature_index: int) -> Polygon | MultiPolygon:
    if isinstance(geometry, Polygon):
        if geometry.is_empty:
            raise GeometryRuleError(f"第 {feature_index} 个要素产生了空面")
        return geometry
    if isinstance(geometry, MultiPolygon):
        if geometry.is_empty:
            raise GeometryRuleError(f"第 {feature_index} 个要素产生了空面")
        return geometry
    if isinstance(geometry, GeometryCollection):
        polygons = [
            part
            for part in geometry.geoms
            if isinstance(part, (Polygon, MultiPolygon)) and not part.is_empty
        ]
        if polygons:
            merged = unary_union(polygons)
            if isinstance(merged, (Polygon, MultiPolygon)):
                return merged
    raise GeometryRuleError(
        f"第 {feature_index} 个要素不是可处理的面几何: {geometry.geom_type}"
    )


def _remove_holes(geometry: Polygon | MultiPolygon) -> Polygon | MultiPolygon:
    if isinstance(geometry, Polygon):
        return Polygon(geometry.exterior)
    merged = unary_union([Polygon(part.exterior) for part in geometry.geoms])
    return _polygonal(merged, 0)


def _metrics(metric_geometry: BaseGeometry) -> GeometryMetrics:
    min_x, min_y, max_x, max_y = metric_geometry.bounds
    edge_lengths: list[float] = []
    vertex_count = 0
    part_vertex_counts: list[int] = []
    part_effective_corner_counts: list[int] = []
    polygons: list[Polygon] = []
    if isinstance(metric_geometry, Polygon):
        polygons = [metric_geometry]
    elif isinstance(metric_geometry, MultiPolygon):
        polygons = list(metric_geometry.geoms)
    for polygon in polygons:
        coords = list(polygon.exterior.coords)
        part_vertex_count = max(0, len(coords) - 1)
        vertex_count += part_vertex_count
        part_vertex_counts.append(part_vertex_count)
        part_effective_corner_counts.append(
            _effective_corner_count(polygon)
        )
        edge_lengths.extend(
            math.hypot(second[0] - first[0], second[1] - first[1])
            for first, second in zip(coords, coords[1:])
        )
    return GeometryMetrics(
        area_km2=abs(metric_geometry.area) / 1_000_000.0,
        width_km=(max_x - min_x) / 1000.0,
        height_km=(max_y - min_y) / 1000.0,
        min_edge_km=(min(edge_lengths) / 1000.0) if edge_lengths else 0.0,
        max_edge_km=(max(edge_lengths) / 1000.0) if edge_lengths else 0.0,
        mean_edge_km=(
            (sum(edge_lengths) / len(edge_lengths) / 1000.0)
            if edge_lengths
            else 0.0
        ),
        vertex_count=vertex_count,
        min_part_vertex_count=min(part_vertex_counts) if part_vertex_counts else 0,
        min_part_effective_corner_count=(
            min(part_effective_corner_counts)
            if part_effective_corner_counts
            else 0
        ),
    )


def _edge_spacing_meets(metrics: GeometryMetrics, target_edge_km: float) -> bool:
    if target_edge_km <= 0:
        return True
    # Exact-edge mode permits only 3 cm of numerical/projection round-trip
    # tolerance. The former 5 m threshold could incorrectly accept a visibly
    # non-exact segment in ArcGIS.
    tolerance_km = max(0.00003, target_edge_km * 1e-9)
    return (
        abs(metrics.min_edge_km - target_edge_km) <= tolerance_km
        and abs(metrics.max_edge_km - target_edge_km) <= tolerance_km
        and abs(metrics.mean_edge_km - target_edge_km) <= tolerance_km
    )


def _meets(metrics: GeometryMetrics, rule: RuleConfig) -> bool:
    area_tol = max(1e-9, rule.min_area_km2 * 1e-9)
    edge_tol = max(1e-9, rule.min_side_km * 1e-9)
    area_ok = (
        True
        if rule.min_area_km2 <= 0
        else metrics.area_km2 + area_tol >= rule.min_area_km2
    )
    if rule.mode == MODE_BUFFER:
        edge_ok = (
            metrics.width_km + edge_tol >= rule.min_side_km
            and metrics.height_km + edge_tol >= rule.min_side_km
        )
    elif rule.mode == MODE_REGULARIZED:
        edge_ok = _edge_spacing_meets(metrics, rule.min_side_km)
    else:
        edge_ok = metrics.min_edge_km + edge_tol >= rule.min_side_km
    shape_ok = (
        metrics.min_part_vertex_count >= 4
        and metrics.min_part_effective_corner_count >= 4
    )
    return area_ok and edge_ok and shape_ok


def _matching_area_fields(dataset: VectorDataset, reports: list[FeatureReport]) -> list[str]:
    numeric_fields = [field for field in dataset.fields if field.field_type.upper() in {"N", "F"}]
    matches: list[str] = []
    for field in numeric_fields:
        compared = 0
        matched = 0
        for feature, report in zip(dataset.features, reports):
            value = feature.properties.get(field.name)
            if value is None or isinstance(value, bool):
                continue
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(numeric):
                continue
            compared += 1
            tolerance = max(0.001, report.before.area_km2 * 0.002)
            matched += int(abs(numeric - report.before.area_km2) <= tolerance)
        if compared and matched / compared >= 0.9:
            name_hint = field.name.lower()
            hinted = any(
                token in name_hint
                for token in ("area", "mj", "km2", "sqkm", "mianji")
            )
            if hinted or (compared >= 3 and matched == compared):
                matches.append(field.name)
    return matches


def _ensure_audit_fields(fields: list[FieldSpec]) -> list[FieldSpec]:
    existing = {field.name.upper() for field in fields}
    result = list(fields)
    for field in (
        FieldSpec("VR_A_KM2", "N", 18, 6),
        FieldSpec("VR_ADD_KM2", "N", 18, 6),
        FieldSpec("VR_S_KM", "N", 18, 6),
        FieldSpec("VR_E_KM", "N", 18, 6),
        FieldSpec("VR_E_MIN", "N", 18, 6),
        FieldSpec("VR_E_MAX", "N", 18, 6),
        FieldSpec("VR_VERT", "N", 8, 0),
        FieldSpec("VR_CORNER", "N", 8, 0),
        FieldSpec("VR_COUNT", "N", 8, 0),
        FieldSpec("VR_GROUP", "N", 8, 0),
        FieldSpec("VR_SOURCE", "C", 254, 0),
        FieldSpec("VR_METHOD", "C", 254, 0),
        FieldSpec("VR_EDIT", "C", 12, 0),
    ):
        if field.name not in existing:
            result.append(field)
    return result


def _write_report(path: Path, reports: Iterable[FeatureReport]) -> None:
    temp = path.with_name(f".{path.name}.tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "输出要素序号",
                "来源要素序号",
                "处理状态",
                "修改前面积_km2",
                "修改后面积_km2",
                "新增采购面积_km2",
                "面积增加比例_%",
                "修改前最小节点边长_km",
                "修改后最小节点边长_km",
                "修改前平均节点间距_km",
                "修改后平均节点间距_km",
                "修改前最大节点边长_km",
                "修改后最大节点边长_km",
                "修改前节点数",
                "修改后节点数",
                "修改后有效转角数",
                "外扩距离_km",
                "是否修复几何",
                "说明",
            ]
        )
        for output_index, report in enumerate(reports, start=1):
            writer.writerow(
                [
                    output_index,
                    ",".join(
                        report.source_labels
                        or [
                            str(value)
                            for value in report.source_indices
                        ]
                    ),
                    report.status,
                    f"{report.before.area_km2:.6f}",
                    f"{report.after.area_km2:.6f}",
                    f"{max(0.0, report.after.area_km2 - report.before.area_km2):.6f}",
                    (
                        f"{max(0.0, report.after.area_km2 - report.before.area_km2) / report.before.area_km2 * 100.0:.3f}"
                        if report.before.area_km2 > 0
                        else ""
                    ),
                    f"{report.before.min_edge_km:.6f}",
                    f"{report.after.min_edge_km:.6f}",
                    f"{report.before.mean_edge_km:.6f}",
                    f"{report.after.mean_edge_km:.6f}",
                    f"{report.before.max_edge_km:.6f}",
                    f"{report.after.max_edge_km:.6f}",
                    report.before.vertex_count,
                    report.after.vertex_count,
                    report.after.min_part_effective_corner_count,
                    f"{report.applied_buffer_km:.6f}",
                    "是" if report.repaired else "否",
                    report.note,
                ]
            )
    os.replace(temp, path)


def _edit_state(report: FeatureReport) -> str:
    if len(report.source_indices) > 1:
        return "已融合"
    if report.changed and report.repaired:
        return "修复+修改"
    if report.changed:
        return "已修改"
    if report.repaired:
        return "已修复"
    return "未修改"


def _crs_label(crs: CRS) -> str:
    authority = crs.to_authority()
    if authority:
        return f"{authority[0]}:{authority[1]} | {crs.name}"
    return crs.name or "自定义坐标系"


def _change_note(
    rule: RuleConfig,
    was_compliant: bool,
    repaired: bool,
    is_point: bool,
    force_modify: bool,
) -> str:
    parts: list[str] = []
    if repaired:
        parts.append("修复无效几何")
    if is_point:
        parts.append("以点为中心生成采购面积最小的严格等边面")
    elif force_modify:
        parts.append("对融合后的原范围重新生成覆盖面")
    elif not was_compliant:
        parts.append("按目标节点间距和面积生成贴边覆盖面")
    if rule.mode == MODE_REGULARIZED and not is_point:
        parts.append("采购面积最小优先，贴边程度次优")
    elif rule.mode == MODE_RECTANGLE:
        parts.append("生成最小旋转矩形包络")
    elif rule.mode == MODE_SQUARE:
        parts.append("生成正方形包络")
    if rule.extra_buffer_km > 0:
        parts.append(f"额外外扩 {rule.extra_buffer_km:g} km")
    return "；".join(parts) if parts else "原几何已达标，保持不变"


def _notify(callback: ProgressCallback | None, current: int, total: int, message: str) -> None:
    if callback is not None:
        callback(current, total, message)
