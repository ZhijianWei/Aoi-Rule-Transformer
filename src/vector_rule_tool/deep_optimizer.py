from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Iterable, Sequence

from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry
from shapely.geometry.polygon import orient

from .engine import (
    _effective_corner_count,
    _maximum_turn_angle_degrees,
)


@dataclass(frozen=True)
class DeepOptimizerConfig:
    """Settings for feasible fixed-edge area minimisation."""

    target_edge_m: float
    required_area_m2: float
    maximum_turn_degrees: float = 150.0
    minimum_vertices: int = 4
    minimum_effective_corners: int = 4
    minimum_corner_turn_degrees: float = 5.0
    edge_tolerance_m: float = 0.02
    minimum_saving_m2: float = 100.0
    flexible_passes: int = 2
    anneal_iterations: int = 1_200
    seed: int = 20260730


@dataclass(frozen=True)
class DeepOptimizationResult:
    polygon: Polygon
    initial_area_m2: float
    final_area_m2: float
    method: str
    flexible_saved_m2: float
    anneal_saved_m2: float

    @property
    def total_saved_m2(self) -> float:
        return self.initial_area_m2 - self.final_area_m2


def edge_lengths(polygon: Polygon) -> list[float]:
    points = list(polygon.exterior.coords[:-1])
    return [
        math.hypot(
            points[(index + 1) % len(points)][0] - point[0],
            points[(index + 1) % len(points)][1] - point[1],
        )
        for index, point in enumerate(points)
    ]


def qualifies_exact_cover(
    candidate: BaseGeometry,
    source: BaseGeometry,
    config: DeepOptimizerConfig,
) -> bool:
    """Return whether a candidate satisfies every hard output constraint."""

    if not isinstance(candidate, Polygon):
        return False
    vertex_count = len(candidate.exterior.coords) - 1
    if vertex_count < config.minimum_vertices:
        return False
    if (
        _effective_corner_count(
            candidate,
            config.minimum_corner_turn_degrees,
        )
        < config.minimum_effective_corners
    ):
        return False
    if candidate.is_empty or not candidate.is_valid or candidate.interiors:
        return False
    if candidate.area + 0.01 < config.required_area_m2:
        return False
    lengths = edge_lengths(candidate)
    if not lengths:
        return False
    if (
        abs(min(lengths) - config.target_edge_m)
        > config.edge_tolerance_m
        or abs(max(lengths) - config.target_edge_m)
        > config.edge_tolerance_m
    ):
        return False
    if (
        _maximum_turn_angle_degrees(candidate)
        > config.maximum_turn_degrees + 1e-7
    ):
        return False
    return candidate.covers(source)


def _angles(points: Sequence[tuple[float, float]]) -> list[float]:
    return [
        math.atan2(
            points[(index + 1) % len(points)][1] - point[1],
            points[(index + 1) % len(points)][0] - point[0],
        )
        for index, point in enumerate(points)
    ]


def _two_link_midpoints(
    first: tuple[float, float],
    last: tuple[float, float],
    edge_m: float,
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    dx = last[0] - first[0]
    dy = last[1] - first[1]
    distance = math.hypot(dx, dy)
    if distance > 2.0 * edge_m + 1e-7 or distance <= 1e-9:
        return None
    half_distance = distance / 2.0
    height = math.sqrt(max(0.0, edge_m * edge_m - half_distance**2))
    midpoint_x = (first[0] + last[0]) / 2.0
    midpoint_y = (first[1] + last[1]) / 2.0
    perpendicular_x = -dy / distance
    perpendicular_y = dx / distance
    return (
        (
            midpoint_x + perpendicular_x * height,
            midpoint_y + perpendicular_y * height,
        ),
        (
            midpoint_x - perpendicular_x * height,
            midpoint_y - perpendicular_y * height,
        ),
    )


def _chain_mode(prefix_count: int, mode: str) -> list[float]:
    if prefix_count <= 1:
        return [1.0] * prefix_count
    positions = [
        index / (prefix_count - 1)
        for index in range(prefix_count)
    ]
    if mode == "constant":
        values = [1.0] * prefix_count
    elif mode == "ramp":
        values = [-1.0 + 2.0 * position for position in positions]
    elif mode == "arch":
        values = [math.sin(math.pi * position) for position in positions]
    elif mode == "wave":
        values = [
            math.sin(math.tau * position)
            for position in positions
        ]
    else:
        raise ValueError(mode)
    maximum = max((abs(value) for value in values), default=0.0)
    return (
        [value / maximum for value in values]
        if maximum > 0
        else values
    )


def _flexible_chain_candidates(
    points: list[tuple[float, float]],
    start: int,
    window: int,
    amplitudes_degrees: Sequence[float],
    edge_m: float,
) -> Iterable[Polygon]:
    count = len(points)
    rotated = points[start:] + points[:start]
    first = rotated[0]
    closes_ring = window == count
    last = first if closes_ring else rotated[window]
    original_angles = _angles(rotated)
    prefix_count = window - 2
    modes = ("constant", "ramp", "arch", "wave")
    seen: set[tuple[tuple[int, int], ...]] = set()

    for mode in modes:
        shape = _chain_mode(prefix_count, mode)
        for amplitude_degrees in amplitudes_degrees:
            adjusted = [
                original_angles[index]
                + math.radians(amplitude_degrees) * shape[index]
                for index in range(prefix_count)
            ]
            chain = [first]
            for direction in adjusted:
                previous = chain[-1]
                chain.append(
                    (
                        previous[0] + edge_m * math.cos(direction),
                        previous[1] + edge_m * math.sin(direction),
                    )
                )
            middle_points = _two_link_midpoints(chain[-1], last, edge_m)
            if middle_points is None:
                continue
            for middle in middle_points:
                complete_chain = chain + [middle, last]
                trial_points = (
                    complete_chain[:-1]
                    if closes_ring
                    else complete_chain[:-1] + rotated[window:]
                )
                rounded_key = tuple(
                    (round(point[0] * 10), round(point[1] * 10))
                    for point in trial_points
                )
                if rounded_key in seen:
                    continue
                seen.add(rounded_key)
                candidate = orient(Polygon(trial_points), sign=1.0)
                if len(candidate.exterior.coords) - 1 >= 4:
                    yield candidate


def _window_options(count: int) -> list[int]:
    options = {
        3,
        4,
        5,
        6,
        8,
        10,
        14,
        18,
        24,
        min(30, count - 2),
        min(40, count - 2),
        max(3, count // 2),
        count,
    }
    return sorted(window for window in options if 3 <= window <= count)


def flexible_chain_search(
    source: BaseGeometry,
    baseline: Polygon,
    config: DeepOptimizerConfig,
) -> Polygon:
    """Monotone coordinate descent while fixed edge lengths stay feasible."""

    current = orient(baseline, sign=1.0)
    amplitudes = (
        -20.0,
        -12.0,
        -7.0,
        -3.0,
        -1.0,
        -0.35,
        0.35,
        1.0,
        3.0,
        7.0,
        12.0,
        20.0,
    )
    for _ in range(max(0, config.flexible_passes)):
        points = list(current.exterior.coords[:-1])
        count = len(points)
        best = current
        for window in _window_options(count):
            starts = range(count) if window < count else range(1)
            for start in starts:
                for candidate in _flexible_chain_candidates(
                    points,
                    start,
                    window,
                    amplitudes,
                    config.target_edge_m,
                ):
                    if (
                        candidate.area
                        >= best.area - config.minimum_saving_m2
                    ):
                        continue
                    if qualifies_exact_cover(candidate, source, config):
                        best = candidate
        if best.area >= current.area - config.minimum_saving_m2:
            break
        current = best
    return current


def annealed_flexible_search(
    source: BaseGeometry,
    baseline: Polygon,
    config: DeepOptimizerConfig,
) -> Polygon:
    """Escape local minima without ever accepting an invalid AOI."""

    rng = random.Random(config.seed)
    current = orient(baseline, sign=1.0)
    best = current
    initial_temperature_m2 = max(250_000.0, current.area * 0.002)
    final_temperature_m2 = 10_000.0
    iterations = max(0, config.anneal_iterations)
    for iteration in range(iterations):
        points = list(current.exterior.coords[:-1])
        count = len(points)
        options = _window_options(count)
        window = rng.choice(options)
        start = 0 if window == count else rng.randrange(count)
        fraction = iteration / max(1, iterations - 1)
        maximum_amplitude = 18.0 * (1.0 - fraction) + 0.25
        amplitude = rng.uniform(-maximum_amplitude, maximum_amplitude)
        proposals = list(
            _flexible_chain_candidates(
                points,
                start,
                window,
                (amplitude,),
                config.target_edge_m,
            )
        )
        rng.shuffle(proposals)
        temperature = initial_temperature_m2 * (
            final_temperature_m2 / initial_temperature_m2
        ) ** fraction
        accepted: Polygon | None = None
        for candidate in proposals:
            delta = candidate.area - current.area
            if (
                delta > 0.0
                and rng.random() >= math.exp(-delta / temperature)
            ):
                continue
            if qualifies_exact_cover(candidate, source, config):
                accepted = candidate
                break
        if accepted is None:
            continue
        current = accepted
        if current.area < best.area - config.minimum_saving_m2:
            best = current
    return best


def optimize_exact_edge_cover(
    source: BaseGeometry,
    baseline: Polygon,
    config: DeepOptimizerConfig,
) -> DeepOptimizationResult:
    """Run deterministic feasible searches and return the smallest result."""

    initial = orient(baseline, sign=1.0)
    if not qualifies_exact_cover(initial, source, config):
        raise ValueError("The baseline does not satisfy the hard constraints")
    if initial.area <= config.required_area_m2 + config.minimum_saving_m2:
        return DeepOptimizationResult(
            polygon=initial,
            initial_area_m2=initial.area,
            final_area_m2=initial.area,
            method="area-floor",
            flexible_saved_m2=0.0,
            anneal_saved_m2=0.0,
        )

    flexible = flexible_chain_search(source, initial, config)
    anneal_config = DeepOptimizerConfig(
        **{
            **config.__dict__,
            "seed": config.seed + 104_729,
        }
    )
    annealed = annealed_flexible_search(
        source,
        flexible,
        anneal_config,
    )
    polish_config = DeepOptimizerConfig(
        **{
            **config.__dict__,
            "flexible_passes": 1,
            "anneal_iterations": 0,
        }
    )
    polished = flexible_chain_search(source, annealed, polish_config)
    candidates = (
        ("baseline", initial),
        ("flex", flexible),
        ("flex+anneal", annealed),
        ("flex+anneal+polish", polished),
    )
    method, best = min(candidates, key=lambda item: item[1].area)
    if not qualifies_exact_cover(best, source, config):
        raise RuntimeError("Deep optimizer returned a non-compliant result")
    return DeepOptimizationResult(
        polygon=best,
        initial_area_m2=initial.area,
        final_area_m2=best.area,
        method=method,
        flexible_saved_m2=max(0.0, initial.area - flexible.area),
        anneal_saved_m2=max(0.0, flexible.area - best.area),
    )
