from __future__ import annotations

import math
import multiprocessing
import os
from concurrent.futures import (
    Future,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    as_completed,
)
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Lock
from typing import Any, Sequence

from shapely.geometry import MultiPoint, MultiPolygon, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from .deep_optimizer import (
    DeepOptimizerConfig,
    optimize_exact_edge_cover,
    qualifies_exact_cover,
)
from .engine import (
    _LocalProjector,
    _apply_rule,
    _edit_state,
    _ensure_audit_fields,
    _matching_area_fields,
    _meets,
    _metrics,
    _notify,
    _point_square_meets,
    _prepare_input_geometry,
    _regularized_cover,
    _required_area_m2,
    _write_report,
)
from .models import (
    FeatureReport,
    FieldSpec,
    ProcessResult,
    ProgressCallback,
    RuleConfig,
    VectorDataset,
    VectorFeature,
)
from .vector_io import read_vector, write_vector


_MINIMUM_AREA_SAVING_M2 = 1_000.0
_DEEP_MINIMUM_SAVING_M2 = 100.0
_FUSION_BATCH_SIZE = 16
_DEEP_RESTART_PERIOD = 5
_POLYGON_DP_MAX_COMPONENT = 12
_POLYGON_DP_MAX_GROUP_PARTS = 3
_AUTO_WORKER_CAP = 24
_SHARED_PROCESS_EXECUTOR: ProcessPoolExecutor | None = None
_SHARED_TASK_FUTURES: dict[
    tuple[Any, Any],
    Future[Any],
] = {}
_SHARED_TASK_LOCK = Lock()
_SHARED_TASK_CACHE_HITS = 0
_SHARED_TASK_CACHE_MISSES = 0


def _parallel_worker_limit(rule: RuleConfig) -> int:
    """Return a deterministic CPU budget without changing search semantics."""

    logical_cpus = max(1, os.cpu_count() or 1)
    if rule.maximum_workers > 0:
        return min(rule.maximum_workers, logical_cpus)
    fast_auto = max(4, math.ceil(logical_cpus * 0.75))
    return min(_AUTO_WORKER_CAP, logical_cpus, fast_auto)


def _ordered_process_map(
    task: Any,
    payloads: Sequence[Any],
    rule: RuleConfig,
    *,
    minimum_parallel_tasks: int = 2,
    progress: ProgressCallback | None = None,
    progress_label: str = "后台计算",
) -> list[Any]:
    """Map in input order while reporting completed worker tasks."""

    payload_list = list(payloads)
    task_total = len(payload_list)
    if not payload_list:
        return []

    def report(completed: int) -> None:
        _notify(
            progress,
            completed,
            task_total,
            f"{progress_label}：已完成 {completed}/{task_total} 个计算任务",
        )

    worker_count = min(
        _parallel_worker_limit(rule),
        task_total,
    )
    if (
        worker_count <= 1
        or task_total < minimum_parallel_tasks
    ):
        results: list[Any] = []
        for position, payload in enumerate(payload_list, start=1):
            results.append(task(payload))
            report(position)
        return results
    if _SHARED_PROCESS_EXECUTOR is not None:
        futures: list[Future[Any]] = []
        global _SHARED_TASK_CACHE_HITS
        global _SHARED_TASK_CACHE_MISSES
        for payload in payload_list:
            key = (task, payload)
            try:
                hash(key)
            except TypeError:
                futures.append(
                    _SHARED_PROCESS_EXECUTOR.submit(
                        task,
                        payload,
                    )
                )
                continue
            with _SHARED_TASK_LOCK:
                future = _SHARED_TASK_FUTURES.get(key)
                if future is None:
                    future = _SHARED_PROCESS_EXECUTOR.submit(
                        task,
                        payload,
                    )
                    _SHARED_TASK_FUTURES[key] = future
                    _SHARED_TASK_CACHE_MISSES += 1
                else:
                    _SHARED_TASK_CACHE_HITS += 1
            futures.append(future)
        future_counts: dict[Future[Any], int] = {}
        for future in futures:
            future_counts[future] = future_counts.get(future, 0) + 1
        completed = 0
        for future in as_completed(future_counts):
            future.result()
            completed += future_counts[future]
            report(completed)
        return [future.result() for future in futures]
    with ProcessPoolExecutor(
        max_workers=worker_count,
        mp_context=multiprocessing.get_context("spawn"),
    ) as executor:
        futures = [
            executor.submit(task, payload)
            for payload in payload_list
        ]
        completed = 0
        for future in as_completed(futures):
            future.result()
            completed += 1
            report(completed)
        return [future.result() for future in futures]


@dataclass(frozen=True)
class _SourcePart:
    uid: int
    parent_feature_index: int
    parent_part_index: int
    source_label: str
    geometry: BaseGeometry
    properties: dict[str, Any]
    repaired: bool
    is_small: bool


@dataclass(frozen=True)
class _WorkingGroup:
    member_uids: tuple[int, ...]
    source_geometry: BaseGeometry
    output_geometry: Polygon
    method: str
    changed: bool
    repaired: bool


@dataclass(frozen=True)
class _FusionCandidate:
    member_uids: tuple[int, ...]
    source_geometry: BaseGeometry
    output_geometry: Polygon
    method: str


@dataclass(frozen=True)
class _FusionChoice:
    first: int
    second: int
    candidate: _FusionCandidate
    saving_m2: float


def _polygon_and_point_parts(geometry: BaseGeometry) -> list[BaseGeometry]:
    if isinstance(geometry, (Polygon, Point)):
        return [geometry]
    if isinstance(geometry, (MultiPolygon, MultiPoint)):
        return list(geometry.geoms)
    raise RuntimeError(f"不支持拆分的几何类型: {geometry.geom_type}")


def _flatten_source_parts(
    dataset: VectorDataset,
    rule: RuleConfig,
) -> list[_SourcePart]:
    """Split every polygon/multipoint part into an independently constrained AOI."""

    parts: list[_SourcePart] = []
    for feature in dataset.features:
        prepared, repaired = _prepare_input_geometry(
            feature.geometry,
            rule.repair_invalid,
            feature.source_index,
        )
        geometries = _polygon_and_point_parts(prepared)
        multiple = len(geometries) > 1
        for part_index, geometry in enumerate(geometries, start=1):
            projector = _LocalProjector(dataset.crs, geometry)
            source_area_km2 = (
                projector.to_metric(geometry).area / 1_000_000.0
            )
            source_label = (
                f"{feature.source_index}.{part_index}"
                if multiple
                else str(feature.source_index)
            )
            parts.append(
                _SourcePart(
                    uid=len(parts) + 1,
                    parent_feature_index=feature.source_index,
                    parent_part_index=part_index,
                    source_label=source_label,
                    geometry=geometry,
                    properties=dict(feature.properties),
                    repaired=repaired,
                    is_small=(
                        isinstance(geometry, Point)
                        or source_area_km2 + 1e-9
                        < rule.min_area_km2
                    ),
                )
            )
    if not parts:
        raise RuntimeError("输入矢量中没有可处理的面或点")
    return parts


def _baseline_task(
    payload: tuple[BaseGeometry, object, RuleConfig, int],
) -> tuple[BaseGeometry, FeatureReport]:
    geometry, source_crs, rule, uid = payload
    return _apply_rule(
        geometry,
        source_crs,
        rule,
        uid,
        source_indices=[uid],
    )


def _baseline_groups(
    dataset: VectorDataset,
    parts: Sequence[_SourcePart],
    rule: RuleConfig,
    progress: ProgressCallback | None,
) -> tuple[list[_WorkingGroup], list[FeatureReport], float]:
    payloads = [
        (part.geometry, dataset.crs, rule, part.uid)
        for part in parts
    ]
    results = _ordered_process_map(
        _baseline_task,
        payloads,
        rule,
        minimum_parallel_tasks=8,
        progress=progress,
        progress_label="严格等边基线计算",
    )

    groups: list[_WorkingGroup] = []
    reports: list[FeatureReport] = []
    baseline_area_km2 = 0.0
    for position, (part, result) in enumerate(
        zip(parts, results),
        start=1,
    ):
        geometry, report = result
        if not isinstance(geometry, Polygon):
            raise RuntimeError(
                f"来源 {part.source_label} 的初始结果不是单一多边形"
            )
        report.repaired = report.repaired or part.repaired
        report.source_labels = [part.source_label]
        groups.append(
            _WorkingGroup(
                member_uids=(part.uid,),
                source_geometry=part.geometry,
                output_geometry=geometry,
                method="严格等边基线",
                changed=report.changed or part.repaired,
                repaired=report.repaired or part.repaired,
            )
        )
        reports.append(report)
        baseline_area_km2 += report.after.area_km2
        _notify(
            progress,
            position,
            len(parts),
            f"正在生成第 {position}/{len(parts)} 个分片基线",
        )
    return groups, reports, baseline_area_km2


def _geometry_vertex_count(geometry: BaseGeometry) -> int:
    polygons = (
        [geometry]
        if isinstance(geometry, Polygon)
        else list(geometry.geoms)
        if isinstance(geometry, MultiPolygon)
        else []
    )
    return sum(
        len(polygon.exterior.coords) - 1
        + sum(
            len(interior.coords) - 1
            for interior in polygon.interiors
        )
        for polygon in polygons
    )


def _conservative_fusion_guide(
    source_crs: object,
    source_geometry: BaseGeometry,
    target_edge_m: float,
) -> tuple[BaseGeometry, bool]:
    """Simplify very dense sources only through an outward-covering guide."""

    if _geometry_vertex_count(source_geometry) <= 800:
        return source_geometry, False
    projector = _LocalProjector(source_crs, source_geometry)
    source_metric = projector.to_metric(source_geometry)
    for tolerance_m in (
        max(50.0, target_edge_m * 0.02),
        max(125.0, target_edge_m * 0.05),
        max(250.0, target_edge_m * 0.10),
    ):
        guide_metric = source_metric.buffer(
            tolerance_m * 2.0,
            quad_segs=2,
            join_style="mitre",
        ).simplify(
            tolerance_m,
            preserve_topology=True,
        )
        if guide_metric.covers(source_metric):
            return projector.from_metric(guide_metric), True
    return projector.from_metric(source_metric.convex_hull), True


def _fusion_candidate_task(
    payload: tuple[
        object,
        tuple[BaseGeometry, ...],
        tuple[int, ...],
        RuleConfig,
        bool,
    ],
) -> _FusionCandidate | None:
    (
        source_crs,
        source_geometries,
        member_uids,
        rule,
        require_source_crs_validity,
    ) = payload
    source_geometry = unary_union(source_geometries)
    guide, simplified = _conservative_fusion_guide(
        source_crs,
        source_geometry,
        rule.min_side_km * 1000.0,
    )
    output_geometry, _ = _apply_rule(
        guide,
        source_crs,
        rule,
        min(member_uids),
        force_modify=True,
        source_indices=list(member_uids),
    )
    if (
        not isinstance(output_geometry, Polygon)
        or (
            require_source_crs_validity
            and (
                not output_geometry.is_valid
                or output_geometry.interiors
            )
        )
    ):
        return None
    projector = _LocalProjector(source_crs, source_geometry)
    source_metric = projector.to_metric(source_geometry)
    output_metric = projector.to_metric(output_geometry)
    metrics = _metrics(output_metric)
    if not output_metric.buffer(0.002).covers(source_metric):
        return None
    if require_source_crs_validity and not (
        output_metric.is_valid
        and not output_metric.interiors
        and _meets(metrics, rule)
    ):
        return None
    # A fused baseline can be a safe rectangle whose area equals the sum of
    # separate outputs. Give the candidate a short fixed-edge shrink search
    # before deciding that fusion is uneconomic. This is especially important
    # for two nearby point tiles.
    quick_config = DeepOptimizerConfig(
        target_edge_m=rule.min_side_km * 1000.0,
        required_area_m2=_required_area_m2(rule),
        maximum_turn_degrees=150.0,
        minimum_vertices=4,
        minimum_effective_corners=4,
        minimum_corner_turn_degrees=5.0,
        edge_tolerance_m=0.03,
        minimum_saving_m2=_DEEP_MINIMUM_SAVING_M2,
        flexible_passes=1,
        anneal_iterations=min(
            100,
            max(40, rule.deep_anneal_iterations),
        ),
        seed=20260730 + sum(member_uids) * 97,
    )
    candidate_method = (
        "经济融合+保守简化"
        if simplified
        else "经济融合"
    )
    if qualifies_exact_cover(
        output_metric,
        source_metric,
        quick_config,
    ):
        quick_result = optimize_exact_edge_cover(
            source_metric,
            output_metric,
            quick_config,
        )
        if (
            quick_result.total_saved_m2
            > _DEEP_MINIMUM_SAVING_M2
        ):
            output_geometry = projector.from_metric(
                quick_result.polygon
            )
            if (
                not isinstance(output_geometry, Polygon)
                or (
                    require_source_crs_validity
                    and (
                        not output_geometry.is_valid
                        or output_geometry.interiors
                    )
                )
            ):
                return None
            candidate_method += "+候选缩面"
    return _FusionCandidate(
        member_uids=member_uids,
        source_geometry=source_geometry,
        output_geometry=output_geometry,
        method=candidate_method,
    )


def _fusion_descriptors(
    dataset: VectorDataset,
    parts_by_uid: dict[int, _SourcePart],
    groups: Sequence[_WorkingGroup],
    rule: RuleConfig,
) -> list[dict[str, object]]:
    all_sources = unary_union(
        [group.source_geometry for group in groups]
    )
    screen_projector = _LocalProjector(dataset.crs, all_sources)
    screen_outputs = [
        screen_projector.to_metric(group.output_geometry)
        for group in groups
    ]
    descriptors: list[dict[str, object]] = []
    max_distance_m = rule.merge_distance_km * 1000.0
    required_area_m2 = _required_area_m2(rule)

    for first in range(len(groups)):
        for second in range(first + 1, len(groups)):
            first_group = groups[first]
            second_group = groups[second]
            member_uids = tuple(
                sorted(
                    first_group.member_uids
                    + second_group.member_uids
                )
            )
            if len(member_uids) > rule.maximum_group_parts:
                continue
            if rule.merge_only_small and not all(
                parts_by_uid[uid].is_small
                for uid in member_uids
            ):
                continue
            if (
                screen_outputs[first].distance(
                    screen_outputs[second]
                )
                > max_distance_m + 50.0
            ):
                continue

            pair_source = unary_union(
                (
                    first_group.source_geometry,
                    second_group.source_geometry,
                )
            )
            pair_projector = _LocalProjector(
                dataset.crs,
                pair_source,
            )
            first_metric = pair_projector.to_metric(
                first_group.output_geometry
            )
            second_metric = pair_projector.to_metric(
                second_group.output_geometry
            )
            distance_m = first_metric.distance(second_metric)
            if distance_m > max_distance_m + 0.02:
                continue
            separate_area_m2 = unary_union(
                (first_metric, second_metric)
            ).area
            source_metric = pair_projector.to_metric(pair_source)
            optimistic_saving_m2 = separate_area_m2 - max(
                required_area_m2,
                source_metric.area,
            )
            if optimistic_saving_m2 <= _MINIMUM_AREA_SAVING_M2:
                continue
            source_vertex_count = _geometry_vertex_count(
                pair_source
            )
            if (
                rule.maximum_fusion_candidate_vertices > 0
                and source_vertex_count
                > rule.maximum_fusion_candidate_vertices
            ):
                continue
            descriptors.append(
                {
                    "first": first,
                    "second": second,
                    "member_uids": member_uids,
                    "separate_area_m2": separate_area_m2,
                    "optimistic_saving_m2": optimistic_saving_m2,
                    "distance_m": distance_m,
                    "source_vertex_count": source_vertex_count,
                }
            )

    descriptors.sort(
        key=lambda item: (
            float(item["optimistic_saving_m2"])
            / max(1, int(item["source_vertex_count"])),
            float(item["optimistic_saving_m2"]),
            -float(item["distance_m"]),
        ),
        reverse=True,
    )
    return descriptors


def _evaluate_fusion_batch(
    dataset: VectorDataset,
    parts_by_uid: dict[int, _SourcePart],
    descriptors: Sequence[dict[str, object]],
    cache: dict[tuple[int, ...], _FusionCandidate | None],
    rule: RuleConfig,
    *,
    require_source_crs_validity: bool,
    progress: ProgressCallback | None,
) -> None:
    missing = [
        descriptor
        for descriptor in descriptors
        if tuple(descriptor["member_uids"]) not in cache
    ]
    if not missing:
        return
    payloads = [
        (
            dataset.crs,
            tuple(
                parts_by_uid[uid].geometry
                for uid in tuple(descriptor["member_uids"])
            ),
            tuple(descriptor["member_uids"]),
            rule,
            require_source_crs_validity,
        )
        for descriptor in missing
    ]
    results = _ordered_process_map(
        _fusion_candidate_task,
        payloads,
        rule,
        minimum_parallel_tasks=4,
        progress=progress,
        progress_label="融合候选计算",
    )
    for descriptor, candidate in zip(missing, results):
        cache[tuple(descriptor["member_uids"])] = candidate


def _best_evaluated_fusion(
    dataset: VectorDataset,
    descriptors: Sequence[dict[str, object]],
    cache: dict[tuple[int, ...], _FusionCandidate | None],
    evaluated_count: int,
) -> _FusionChoice | None:
    best: _FusionChoice | None = None
    for descriptor in descriptors[:evaluated_count]:
        member_uids = tuple(descriptor["member_uids"])
        candidate = cache.get(member_uids)
        if candidate is None:
            continue
        projector = _LocalProjector(
            dataset.crs,
            candidate.source_geometry,
        )
        candidate_area_m2 = projector.to_metric(
            candidate.output_geometry
        ).area
        saving_m2 = (
            float(descriptor["separate_area_m2"])
            - candidate_area_m2
        )
        if saving_m2 <= _MINIMUM_AREA_SAVING_M2:
            continue
        choice = _FusionChoice(
            first=int(descriptor["first"]),
            second=int(descriptor["second"]),
            candidate=candidate,
            saving_m2=saving_m2,
        )
        if best is None or choice.saving_m2 > best.saving_m2:
            best = choice
    return best


def _remaining_optimistic_saving_upper_bound(
    descriptors: Sequence[dict[str, object]],
    start: int,
) -> float:
    """Return a valid absolute-saving bound for every unevaluated candidate."""

    return max(
        (
            float(descriptor["optimistic_saving_m2"])
            for descriptor in descriptors[start:]
        ),
        default=-math.inf,
    )


def _deep_restart_seed(group_index: int, round_number: int) -> int:
    """Cycle deterministic seeds so a refined geometry gets fresh restarts."""

    return (
        20260730
        + group_index * 1009
        + ((round_number - 1) % _DEEP_RESTART_PERIOD) * 104729
    )


def _mask_is_connected(
    mask: int,
    adjacency: Sequence[int],
) -> bool:
    first_bit = mask & -mask
    reached = first_bit
    frontier = first_bit
    while frontier:
        bit = frontier & -frontier
        frontier ^= bit
        index = bit.bit_length() - 1
        new_bits = adjacency[index] & mask & ~reached
        reached |= new_bits
        frontier |= new_bits
    return reached == mask


def _optimal_small_point_fusion(
    dataset: VectorDataset,
    parts: Sequence[_SourcePart],
    initial_groups: Sequence[_WorkingGroup],
    rule: RuleConfig,
    progress: ProgressCallback | None,
) -> tuple[list[_WorkingGroup], int] | None:
    """Globally partition small point components by minimum summed area.

    Pairwise greedy fusion can commit to an almost-tied pair and prevent a
    much better three-point grouping. For point datasets with at most ten
    members per connected component, enumerate connected subsets and solve the
    exact set-partition dynamic program.
    """

    if (
        not rule.merge_nearby
        or len(initial_groups) < 2
        or not all(isinstance(part.geometry, Point) for part in parts)
    ):
        return None
    total = len(initial_groups)
    adjacency_global = [0] * total
    max_distance_m = rule.merge_distance_km * 1000.0
    for first in range(total):
        for second in range(first + 1, total):
            pair_source = unary_union(
                (
                    initial_groups[first].source_geometry,
                    initial_groups[second].source_geometry,
                )
            )
            projector = _LocalProjector(dataset.crs, pair_source)
            distance_m = projector.to_metric(
                initial_groups[first].output_geometry
            ).distance(
                projector.to_metric(
                    initial_groups[second].output_geometry
                )
            )
            if distance_m <= max_distance_m + 0.02:
                adjacency_global[first] |= 1 << second
                adjacency_global[second] |= 1 << first

    components: list[list[int]] = []
    unseen = set(range(total))
    while unseen:
        start = min(unseen)
        component: list[int] = []
        stack = [start]
        unseen.remove(start)
        while stack:
            current = stack.pop()
            component.append(current)
            neighbours = [
                index
                for index in list(unseen)
                if adjacency_global[current] & (1 << index)
            ]
            for neighbour in neighbours:
                unseen.remove(neighbour)
                stack.append(neighbour)
        components.append(sorted(component))
    if any(len(component) > 10 for component in components):
        return None

    optimized_groups: list[_WorkingGroup] = []
    fusion_operations = 0
    for component_number, component in enumerate(
        components,
        start=1,
    ):
        if len(component) == 1:
            optimized_groups.append(initial_groups[component[0]])
            continue
        local_count = len(component)
        local_adjacency = [0] * local_count
        for local_first, global_first in enumerate(component):
            for local_second, global_second in enumerate(component):
                if adjacency_global[global_first] & (
                    1 << global_second
                ):
                    local_adjacency[local_first] |= (
                        1 << local_second
                    )

        component_source = unary_union(
            [
                initial_groups[index].source_geometry
                for index in component
            ]
        )
        component_projector = _LocalProjector(
            dataset.crs,
            component_source,
        )
        candidates: dict[
            int,
            tuple[float, _WorkingGroup],
        ] = {}
        for local_index, global_index in enumerate(component):
            group = initial_groups[global_index]
            candidates[1 << local_index] = (
                component_projector.to_metric(
                    group.output_geometry
                ).area,
                group,
            )

        full_mask = (1 << local_count) - 1
        subset_specs: list[
            tuple[
                int,
                list[_WorkingGroup],
                tuple[int, ...],
                tuple[
                    object,
                    tuple[BaseGeometry, ...],
                    tuple[int, ...],
                    RuleConfig,
                    bool,
                ],
            ]
        ] = []
        for mask in range(1, full_mask + 1):
            member_count = mask.bit_count()
            if (
                member_count < 2
                or member_count > rule.maximum_group_parts
                or not _mask_is_connected(mask, local_adjacency)
            ):
                continue
            member_groups = [
                initial_groups[component[local_index]]
                for local_index in range(local_count)
                if mask & (1 << local_index)
            ]
            member_uids = tuple(
                sorted(
                    uid
                    for group in member_groups
                    for uid in group.member_uids
                )
            )
            subset_specs.append(
                (
                    mask,
                    member_groups,
                    member_uids,
                    (
                        dataset.crs,
                        tuple(
                            parts[uid - 1].geometry
                            for uid in member_uids
                        ),
                        member_uids,
                        rule,
                        True,
                    ),
                )
            )

        payloads = [
            spec[3]
            for spec in subset_specs
        ]
        subset_results = _ordered_process_map(
            _fusion_candidate_task,
            payloads,
            rule,
            progress=progress,
            progress_label="点集融合组合计算",
        )
        for spec, candidate in zip(
            subset_specs,
            subset_results,
        ):
            if candidate is None:
                continue
            mask, member_groups, member_uids, _payload = spec
            candidates[mask] = (
                component_projector.to_metric(
                    candidate.output_geometry
                ).area,
                _WorkingGroup(
                    member_uids=member_uids,
                    source_geometry=candidate.source_geometry,
                    output_geometry=candidate.output_geometry,
                    method=(
                        f"{candidate.method}+点集全局分区"
                    ),
                    changed=True,
                    repaired=any(
                        group.repaired
                        for group in member_groups
                    ),
                ),
            )

        best_cost: dict[int, float] = {0: 0.0}
        best_partition: dict[int, list[int]] = {0: []}
        for covered_mask in range(full_mask + 1):
            if covered_mask not in best_cost:
                continue
            remaining = full_mask ^ covered_mask
            if remaining == 0:
                continue
            first_bit = remaining & -remaining
            for candidate_mask, (area_m2, _group) in candidates.items():
                if (
                    not candidate_mask & first_bit
                    or candidate_mask & covered_mask
                ):
                    continue
                new_mask = covered_mask | candidate_mask
                new_cost = best_cost[covered_mask] + area_m2
                if (
                    new_mask not in best_cost
                    or new_cost < best_cost[new_mask] - 0.01
                ):
                    best_cost[new_mask] = new_cost
                    best_partition[new_mask] = (
                        best_partition[covered_mask]
                        + [candidate_mask]
                    )

        selected_masks = best_partition.get(full_mask)
        if selected_masks is None:
            return None
        singleton_cost = sum(
            candidates[1 << index][0]
            for index in range(local_count)
        )
        if (
            best_cost[full_mask]
            >= singleton_cost - _MINIMUM_AREA_SAVING_M2
        ):
            selected_masks = [
                1 << index
                for index in range(local_count)
            ]
        selected_groups = [
            candidates[mask][1]
            for mask in selected_masks
        ]
        optimized_groups.extend(selected_groups)
        fusion_operations += (
            local_count - len(selected_groups)
        )
        _notify(
            progress,
            component_number,
            len(components),
            (
                f"点集全局融合 {component_number}/"
                f"{len(components)}：评估 {len(subset_specs)} 个组合，"
                f"输出 {len(selected_groups)} 个面"
            ),
        )

    optimized_groups.sort(
        key=lambda group: min(group.member_uids)
    )
    return optimized_groups, fusion_operations


def _greedy_area_saving_fusion(
    dataset: VectorDataset,
    parts: Sequence[_SourcePart],
    initial_groups: Sequence[_WorkingGroup],
    rule: RuleConfig,
    progress: ProgressCallback | None,
    *,
    pruning_strategy: str = "safe_absolute",
) -> tuple[list[_WorkingGroup], int]:
    if not rule.merge_nearby or len(initial_groups) < 2:
        return list(initial_groups), 0
    if pruning_strategy not in {
        "safe_absolute",
        "relaxed_absolute",
        "complexity_first_feasible",
    }:
        raise ValueError(pruning_strategy)

    groups = list(initial_groups)
    parts_by_uid = {part.uid: part for part in parts}
    cache: dict[tuple[int, ...], _FusionCandidate | None] = {}
    fusion_count = 0
    round_number = 0

    while True:
        if (
            rule.maximum_fusion_rounds > 0
            and fusion_count >= rule.maximum_fusion_rounds
        ):
            _notify(
                progress,
                fusion_count,
                rule.maximum_fusion_rounds,
                (
                    "快捷融合达到轮数上限，"
                    "保留当前全部合规结果"
                ),
            )
            break
        round_number += 1
        descriptors = _fusion_descriptors(
            dataset,
            parts_by_uid,
            groups,
            rule,
        )
        if not descriptors:
            break
        if pruning_strategy in {
            "safe_absolute",
            "relaxed_absolute",
        }:
            descriptors.sort(
                key=lambda item: float(
                    item["optimistic_saving_m2"]
                ),
                reverse=True,
            )
        if rule.maximum_fusion_candidates_per_round > 0:
            descriptors = descriptors[
                : rule.maximum_fusion_candidates_per_round
            ]
        best: _FusionChoice | None = None
        if pruning_strategy in {
            "safe_absolute",
            "relaxed_absolute",
        }:
            evaluated_count = 0
            while evaluated_count < len(descriptors):
                batch_end = min(
                    len(descriptors),
                    evaluated_count + _FUSION_BATCH_SIZE,
                )
                _evaluate_fusion_batch(
                    dataset,
                    parts_by_uid,
                    descriptors[evaluated_count:batch_end],
                    cache,
                    rule,
                    require_source_crs_validity=(
                        pruning_strategy == "safe_absolute"
                    ),
                    progress=progress,
                )
                evaluated_count = batch_end
                best = _best_evaluated_fusion(
                    dataset,
                    descriptors,
                    cache,
                    evaluated_count,
                )
                # This is a valid branch bound over every unevaluated
                # candidate, independent of descriptor ordering.
                remaining_upper = _remaining_optimistic_saving_upper_bound(
                    descriptors,
                    evaluated_count,
                )
                if (
                    best is not None
                    and best.saving_m2 + 0.01
                    >= remaining_upper
                ):
                    break
                _notify(
                    progress,
                    evaluated_count,
                    len(descriptors),
                    (
                        f"融合第 {round_number} 轮：已评估 "
                        f"{evaluated_count}/{len(descriptors)} 个候选"
                    ),
                )
        else:
            # Deliberately reproduce the independent
            # saving-per-complexity basin: first reuse any cached feasible
            # candidate, then stop at the first new batch that contains one.
            best = _best_evaluated_fusion(
                dataset,
                descriptors,
                cache,
                len(descriptors),
            )
            missing = [
                descriptor
                for descriptor in descriptors
                if tuple(descriptor["member_uids"]) not in cache
            ]
            evaluated_count = 0
            while best is None and evaluated_count < len(missing):
                batch_end = min(
                    len(missing),
                    evaluated_count + _FUSION_BATCH_SIZE,
                )
                _evaluate_fusion_batch(
                    dataset,
                    parts_by_uid,
                    missing[evaluated_count:batch_end],
                    cache,
                    rule,
                    require_source_crs_validity=False,
                    progress=progress,
                )
                evaluated_count = batch_end
                best = _best_evaluated_fusion(
                    dataset,
                    descriptors,
                    cache,
                    len(descriptors),
                )
                _notify(
                    progress,
                    evaluated_count,
                    len(missing),
                    (
                        f"复杂度首可行第 {round_number} 轮："
                        f"已评估 {evaluated_count}/"
                        f"{len(missing)} 个新候选"
                    ),
                )
        if best is None:
            break

        first_group = groups[best.first]
        second_group = groups[best.second]
        candidate = best.candidate
        groups = [
            group
            for index, group in enumerate(groups)
            if index not in {best.first, best.second}
        ]
        groups.append(
            _WorkingGroup(
                member_uids=candidate.member_uids,
                source_geometry=candidate.source_geometry,
                output_geometry=candidate.output_geometry,
                method=candidate.method,
                changed=True,
                repaired=(
                    first_group.repaired
                    or second_group.repaired
                ),
            )
        )
        groups.sort(key=lambda group: min(group.member_uids))
        fusion_count += 1
        _notify(
            progress,
            fusion_count,
            max(1, len(parts) - 1),
            (
                f"已完成第 {fusion_count} 次经济融合，"
                f"本次减少 {best.saving_m2 / 1_000_000.0:.3f} km²"
            ),
        )
    return groups, fusion_count


def _deep_task(
    payload: tuple[
        object,
        BaseGeometry,
        Polygon,
        DeepOptimizerConfig,
    ],
) -> tuple[Polygon, str, float]:
    source_crs, source_geometry, output_geometry, config = payload
    projector = _LocalProjector(source_crs, source_geometry)
    source_metric = projector.to_metric(source_geometry)
    output_metric = projector.to_metric(output_geometry)
    if not isinstance(output_metric, Polygon):
        return output_geometry, "跳过非单面", 0.0
    if not qualifies_exact_cover(
        output_metric,
        source_metric,
        config,
    ):
        return output_geometry, "跳过不适用基线", 0.0
    result = optimize_exact_edge_cover(
        source_metric,
        output_metric,
        config,
    )
    optimized = projector.from_metric(result.polygon)
    if (
        not isinstance(optimized, Polygon)
        or not optimized.is_valid
        or optimized.interiors
    ):
        return output_geometry, "跳过非单面结果", 0.0
    return optimized, result.method, result.total_saved_m2


def _deep_optimize_groups(
    dataset: VectorDataset,
    groups: Sequence[_WorkingGroup],
    rule: RuleConfig,
    progress: ProgressCallback | None,
) -> tuple[list[_WorkingGroup], int]:
    if (
        not rule.deep_optimize
        or rule.deep_top_count <= 0
        or rule.deep_anneal_iterations <= 0
    ):
        return list(groups), 0

    required_area_m2 = _required_area_m2(rule)
    current = list(groups)
    optimized_indices: set[int] = set()
    stagnant_rounds = 0
    for round_number in range(1, rule.deep_rounds + 1):
        potentials: list[tuple[float, int]] = []
        for index, group in enumerate(current):
            projector = _LocalProjector(
                dataset.crs,
                group.source_geometry,
            )
            source_metric = projector.to_metric(
                group.source_geometry
            )
            output_metric = projector.to_metric(
                group.output_geometry
            )
            potential = output_metric.area - max(
                required_area_m2,
                source_metric.area,
            )
            potentials.append((potential, index))
        selected = [
            index
            for potential, index in sorted(
                potentials,
                reverse=True,
            )[: rule.deep_top_count]
            if potential > _MINIMUM_AREA_SAVING_M2
        ]
        if not selected:
            break

        payloads: list[
            tuple[
                object,
                BaseGeometry,
                Polygon,
                DeepOptimizerConfig,
            ]
        ] = []
        for index in selected:
            payloads.append(
                (
                    dataset.crs,
                    current[index].source_geometry,
                    current[index].output_geometry,
                    DeepOptimizerConfig(
                        target_edge_m=(
                            rule.min_side_km * 1000.0
                        ),
                        required_area_m2=required_area_m2,
                        maximum_turn_degrees=150.0,
                        minimum_vertices=4,
                        minimum_effective_corners=4,
                        minimum_corner_turn_degrees=5.0,
                        edge_tolerance_m=0.03,
                        minimum_saving_m2=(
                            _DEEP_MINIMUM_SAVING_M2
                        ),
                        flexible_passes=1,
                        anneal_iterations=(
                            rule.deep_anneal_iterations
                        ),
                        seed=_deep_restart_seed(
                            index,
                            round_number,
                        ),
                    ),
                )
            )

        results = _ordered_process_map(
            _deep_task,
            payloads,
            rule,
            progress=progress,
            progress_label=(
                f"深度缩面第 {round_number}/"
                f"{rule.deep_rounds} 轮计算"
            ),
        )

        next_groups = list(current)
        round_saved_m2 = 0.0
        for position, (index, result) in enumerate(
            zip(selected, results),
            start=1,
        ):
            geometry, _method, saved_m2 = result
            group = current[index]
            if saved_m2 > _DEEP_MINIMUM_SAVING_M2:
                projector = _LocalProjector(
                    dataset.crs,
                    group.source_geometry,
                )
                source_metric = projector.to_metric(
                    group.source_geometry
                )
                output_metric = projector.to_metric(geometry)
                metrics = _metrics(output_metric)
                if (
                    geometry.is_valid
                    and not geometry.interiors
                    and _meets(metrics, rule)
                    and not output_metric.interiors
                    and output_metric.buffer(0.002).covers(
                        source_metric
                    )
                ):
                    base_method = group.method.split(
                        "+深度缩面",
                        1,
                    )[0]
                    next_groups[index] = replace(
                        group,
                        output_geometry=geometry,
                        method=(
                            f"{base_method}+深度缩面"
                            f"×{round_number}"
                        ),
                        changed=True,
                    )
                    optimized_indices.add(index)
                    round_saved_m2 += saved_m2
            _notify(
                progress,
                position,
                len(selected),
                (
                    f"深度缩面第 {round_number}/"
                    f"{rule.deep_rounds} 轮 "
                    f"{position}/{len(selected)}："
                    f"减少 {max(0.0, saved_m2) / 1_000_000.0:.3f} km²"
                ),
            )
        current = next_groups
        if round_saved_m2 <= _DEEP_MINIMUM_SAVING_M2:
            stagnant_rounds += 1
            if (
                stagnant_rounds
                >= rule.deep_stagnation_patience
            ):
                break
        else:
            stagnant_rounds = 0
    return current, len(optimized_indices)


def _groups_total_area_km2(
    dataset: VectorDataset,
    groups: Sequence[_WorkingGroup],
) -> float:
    return sum(
        _LocalProjector(
            dataset.crs,
            group.source_geometry,
        )
        .to_metric(group.output_geometry)
        .area
        / 1_000_000.0
        for group in groups
    )


def _normalize_source_crs_topology(
    group: _WorkingGroup,
) -> _WorkingGroup:
    """Repair projection-rounding topology without relaxing final rules."""

    geometry = group.output_geometry
    if (
        not isinstance(geometry, Polygon)
        or geometry.is_valid
    ):
        return group
    repaired = geometry.buffer(0)
    if (
        not isinstance(repaired, Polygon)
        or repaired.interiors
        or not repaired.is_valid
    ):
        return group
    return replace(
        group,
        output_geometry=repaired,
        method=f"{group.method}+数值拓扑归一化",
        repaired=True,
    )


def _strict_rebase_task(
    payload: tuple[
        object,
        tuple[BaseGeometry, ...],
        tuple[int, ...],
        RuleConfig,
    ],
) -> _FusionCandidate | None:
    """Rebuild a chosen legacy grouping as an exact chain in one metre frame."""

    source_crs, source_geometries, member_uids, rule = payload
    source_geometry = unary_union(source_geometries)
    guide, simplified = _conservative_fusion_guide(
        source_crs,
        source_geometry,
        rule.min_side_km * 1000.0,
    )
    projector = _LocalProjector(source_crs, source_geometry)
    source_metric = projector.to_metric(source_geometry)
    guide_metric = projector.to_metric(guide)
    output_metric = _regularized_cover(
        guide_metric,
        rule,
        force_single=True,
        extra_m=rule.extra_buffer_km * 1000.0,
    )
    if (
        not isinstance(output_metric, Polygon)
        or not output_metric.is_valid
        or output_metric.interiors
        or not _meets(_metrics(output_metric), rule)
        or not output_metric.buffer(0.002).covers(source_metric)
    ):
        return None
    quick_config = DeepOptimizerConfig(
        target_edge_m=rule.min_side_km * 1000.0,
        required_area_m2=_required_area_m2(rule),
        maximum_turn_degrees=150.0,
        minimum_vertices=4,
        minimum_effective_corners=4,
        minimum_corner_turn_degrees=5.0,
        edge_tolerance_m=0.03,
        minimum_saving_m2=_DEEP_MINIMUM_SAVING_M2,
        flexible_passes=1,
        anneal_iterations=min(
            80,
            max(30, rule.deep_anneal_iterations),
        ),
        seed=20260730 + sum(member_uids) * 193,
    )
    quick_result = optimize_exact_edge_cover(
        source_metric,
        output_metric,
        quick_config,
    )
    quick_optimized = (
        quick_result.total_saved_m2
        > _DEEP_MINIMUM_SAVING_M2
    )
    if quick_optimized:
        output_metric = quick_result.polygon
    output_geometry = projector.from_metric(output_metric)
    if (
        isinstance(output_geometry, Polygon)
        and not output_geometry.is_valid
    ):
        repaired = output_geometry.buffer(0)
        if isinstance(repaired, Polygon):
            output_geometry = repaired
    if (
        not isinstance(output_geometry, Polygon)
        or not output_geometry.is_valid
        or output_geometry.interiors
    ):
        return None
    roundtrip_metric = projector.to_metric(output_geometry)
    if (
        not roundtrip_metric.is_valid
        or roundtrip_metric.interiors
        or not _meets(_metrics(roundtrip_metric), rule)
        or not roundtrip_metric.buffer(0.002).covers(source_metric)
    ):
        return None
    method = "共同米制严格重链"
    if simplified:
        method += "+保守简化"
    if quick_optimized:
        method += "+候选快速缩面"
    return _FusionCandidate(
        member_uids=member_uids,
        source_geometry=source_geometry,
        output_geometry=output_geometry,
        method=method,
    )


def _strict_rebase_relaxed_groups(
    dataset: VectorDataset,
    parts: Sequence[_SourcePart],
    groups: Sequence[_WorkingGroup],
    rule: RuleConfig,
    progress: ProgressCallback | None,
) -> list[_WorkingGroup]:
    """Convert relaxed fusion drafts into strict final-chain starting shapes."""

    parts_by_uid = {
        part.uid: part
        for part in parts
    }
    fused_specs = [
        (
            index,
            group,
            (
                dataset.crs,
                tuple(
                    parts_by_uid[uid].geometry
                    for uid in group.member_uids
                ),
                group.member_uids,
                rule,
            ),
        )
        for index, group in enumerate(groups)
        if len(group.member_uids) > 1
    ]
    if not fused_specs:
        return list(groups)
    payloads = [
        spec[2]
        for spec in fused_specs
    ]
    candidates = _ordered_process_map(
        _strict_rebase_task,
        payloads,
        rule,
        progress=progress,
        progress_label="严格重链计算",
    )
    rebased = list(groups)
    for position, (spec, candidate) in enumerate(
        zip(fused_specs, candidates),
        start=1,
    ):
        index, group, _payload = spec
        if candidate is not None:
            rebased[index] = replace(
                group,
                source_geometry=candidate.source_geometry,
                output_geometry=candidate.output_geometry,
                method=(
                    f"{group.method}+{candidate.method}"
                ),
                repaired=(
                    group.repaired
                    or not candidate.output_geometry.equals_exact(
                        group.output_geometry,
                        0.0,
                    )
                ),
            )
        _notify(
            progress,
            position,
            len(fused_specs),
            (
                f"正在将宽松分组严格重链 "
                f"{position}/{len(fused_specs)}"
            ),
        )
    return rebased


def _quick_optimize_partition_singletons(
    dataset: VectorDataset,
    groups: Sequence[_WorkingGroup],
    rule: RuleConfig,
    progress: ProgressCallback | None,
) -> list[_WorkingGroup]:
    """Give singleton and fused DP candidates the same preview budget."""

    payloads = [
        (
            dataset.crs,
            group.source_geometry,
            group.output_geometry,
            DeepOptimizerConfig(
                target_edge_m=rule.min_side_km * 1000.0,
                required_area_m2=_required_area_m2(rule),
                maximum_turn_degrees=150.0,
                minimum_vertices=4,
                minimum_effective_corners=4,
                minimum_corner_turn_degrees=5.0,
                edge_tolerance_m=0.03,
                minimum_saving_m2=_DEEP_MINIMUM_SAVING_M2,
                flexible_passes=1,
                anneal_iterations=min(
                    80,
                    max(30, rule.deep_anneal_iterations),
                ),
                seed=20260730 + index * 193,
            ),
        )
        for index, group in enumerate(groups)
    ]
    results = _ordered_process_map(
        _deep_task,
        payloads,
        rule,
        progress=progress,
        progress_label="局部分区预缩面计算",
    )
    optimized: list[_WorkingGroup] = []
    for group, (
        geometry,
        method,
        saved_m2,
    ) in zip(groups, results):
        if saved_m2 > _DEEP_MINIMUM_SAVING_M2:
            optimized.append(
                replace(
                    group,
                    output_geometry=geometry,
                    method=f"{group.method}+分区预缩面",
                    changed=True,
                )
            )
        else:
            optimized.append(group)
    _notify(
        progress,
        len(groups),
        len(groups),
        "已完成局部集合划分的单面公平预缩面",
    )
    return optimized


def _split_component_by_weak_mst_links(
    component: Sequence[int],
    distances_m: dict[tuple[int, int], float],
    maximum_size: int,
) -> list[list[int]]:
    """Cut the longest weak bridges of an MST until chunks are manageable."""

    nodes = sorted(component)
    if len(nodes) <= maximum_size:
        return [nodes]
    node_set = set(nodes)
    edges = sorted(
        (
            (distance, first, second)
            for (first, second), distance in distances_m.items()
            if first in node_set and second in node_set
        ),
        key=lambda item: (
            item[0],
            item[1],
            item[2],
        ),
    )
    parent = {
        node: node
        for node in nodes
    }

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    mst_edges: list[tuple[float, int, int]] = []
    for distance, first, second in edges:
        first_root = find(first)
        second_root = find(second)
        if first_root == second_root:
            continue
        parent[second_root] = first_root
        mst_edges.append((distance, first, second))
        if len(mst_edges) == len(nodes) - 1:
            break
    if len(mst_edges) != len(nodes) - 1:
        return [
            nodes[index : index + maximum_size]
            for index in range(0, len(nodes), maximum_size)
        ]

    active_edges = list(mst_edges)

    def active_components() -> list[list[int]]:
        adjacency = {
            node: set()
            for node in nodes
        }
        for _distance, first, second in active_edges:
            adjacency[first].add(second)
            adjacency[second].add(first)
        result: list[list[int]] = []
        unseen = set(nodes)
        while unseen:
            start = min(unseen)
            unseen.remove(start)
            stack = [start]
            members: list[int] = []
            while stack:
                current = stack.pop()
                members.append(current)
                for neighbour in sorted(
                    adjacency[current] & unseen
                ):
                    unseen.remove(neighbour)
                    stack.append(neighbour)
            result.append(sorted(members))
        return result

    chunks = active_components()
    while any(len(chunk) > maximum_size for chunk in chunks):
        largest = max(
            (
                chunk
                for chunk in chunks
                if len(chunk) > maximum_size
            ),
            key=lambda item: (
                len(item),
                -min(item),
            ),
        )
        largest_set = set(largest)
        removable = [
            edge
            for edge in active_edges
            if (
                edge[1] in largest_set
                and edge[2] in largest_set
            )
        ]
        if not removable:
            break
        cut_edge = max(
            removable,
            key=lambda item: (
                item[0],
                item[1],
                item[2],
            ),
        )
        active_edges.remove(cut_edge)
        chunks = active_components()
    return sorted(
        chunks,
        key=lambda item: min(item),
    )


def _optimal_small_polygon_partition(
    dataset: VectorDataset,
    parts: Sequence[_SourcePart],
    initial_groups: Sequence[_WorkingGroup],
    rule: RuleConfig,
    progress: ProgressCallback | None,
) -> tuple[list[_WorkingGroup], int] | None:
    """Exactly partition small polygon components over 1/2/3-part groups."""

    if (
        not rule.merge_nearby
        or len(initial_groups) < 2
        or rule.maximum_group_parts < 2
        or not all(
            isinstance(part.geometry, Polygon)
            for part in parts
        )
    ):
        return None
    total = len(initial_groups)
    adjacency_global = [0] * total
    adjacency_distances_m: dict[
        tuple[int, int],
        float,
    ] = {}
    max_distance_m = rule.merge_distance_km * 1000.0
    for first in range(total):
        for second in range(first + 1, total):
            pair_source = unary_union(
                (
                    initial_groups[first].source_geometry,
                    initial_groups[second].source_geometry,
                )
            )
            projector = _LocalProjector(
                dataset.crs,
                pair_source,
            )
            distance_m = projector.to_metric(
                initial_groups[first].output_geometry
            ).distance(
                projector.to_metric(
                    initial_groups[second].output_geometry
                )
            )
            if distance_m <= max_distance_m + 0.02:
                adjacency_global[first] |= 1 << second
                adjacency_global[second] |= 1 << first
                adjacency_distances_m[
                    (first, second)
                ] = distance_m

    components: list[list[int]] = []
    unseen = set(range(total))
    while unseen:
        start = min(unseen)
        unseen.remove(start)
        component: list[int] = []
        stack = [start]
        while stack:
            current = stack.pop()
            component.append(current)
            neighbours = [
                index
                for index in list(unseen)
                if adjacency_global[current] & (1 << index)
            ]
            for neighbour in neighbours:
                unseen.remove(neighbour)
                stack.append(neighbour)
        components.append(sorted(component))
    original_component_sizes = [
        len(component)
        for component in components
    ]
    components = [
        chunk
        for component in components
        for chunk in _split_component_by_weak_mst_links(
            component,
            adjacency_distances_m,
            _POLYGON_DP_MAX_COMPONENT,
        )
    ]
    if original_component_sizes != [
        len(component)
        for component in components
    ]:
        _notify(
            progress,
            1,
            1,
            (
                "多边形连通簇已按弱桥切分："
                f"{','.join(str(size) for size in original_component_sizes)}"
                " -> "
                f"{','.join(str(len(component)) for component in components)}"
            ),
        )
    if any(
        len(component) > _POLYGON_DP_MAX_COMPONENT
        for component in components
    ):
        return None
    partition_groups = _quick_optimize_partition_singletons(
        dataset,
        initial_groups,
        rule,
        progress,
    )

    parts_by_uid = {
        part.uid: part
        for part in parts
    }
    optimized_groups: list[_WorkingGroup] = []
    fusion_operations = 0
    maximum_subset_size = min(
        _POLYGON_DP_MAX_GROUP_PARTS,
        rule.maximum_group_parts,
    )
    for component_number, component in enumerate(
        components,
        start=1,
    ):
        if len(component) == 1:
            optimized_groups.append(
                partition_groups[component[0]]
            )
            continue
        local_count = len(component)
        local_adjacency = [0] * local_count
        for local_first, global_first in enumerate(component):
            for local_second, global_second in enumerate(component):
                if adjacency_global[global_first] & (
                    1 << global_second
                ):
                    local_adjacency[local_first] |= (
                        1 << local_second
                    )
        component_source = unary_union(
            [
                partition_groups[index].source_geometry
                for index in component
            ]
        )
        component_projector = _LocalProjector(
            dataset.crs,
            component_source,
        )
        candidates: dict[
            int,
            tuple[float, _WorkingGroup],
        ] = {}
        for local_index, global_index in enumerate(component):
            group = partition_groups[global_index]
            candidates[1 << local_index] = (
                component_projector.to_metric(
                    group.output_geometry
                ).area,
                group,
            )

        full_mask = (1 << local_count) - 1
        subset_specs: list[
            tuple[
                int,
                list[_WorkingGroup],
                tuple[int, ...],
                tuple[
                    object,
                    tuple[BaseGeometry, ...],
                    tuple[int, ...],
                    RuleConfig,
                ],
            ]
        ] = []
        for mask in range(1, full_mask + 1):
            member_count = mask.bit_count()
            if (
                member_count < 2
                or member_count > maximum_subset_size
                or not _mask_is_connected(
                    mask,
                    local_adjacency,
                )
            ):
                continue
            member_groups = [
                partition_groups[component[local_index]]
                for local_index in range(local_count)
                if mask & (1 << local_index)
            ]
            member_uids = tuple(
                sorted(
                    uid
                    for group in member_groups
                    for uid in group.member_uids
                )
            )
            subset_specs.append(
                (
                    mask,
                    member_groups,
                    member_uids,
                    (
                        dataset.crs,
                        tuple(
                            parts_by_uid[uid].geometry
                            for uid in member_uids
                        ),
                        member_uids,
                        rule,
                    ),
                )
            )
        payloads = [
            spec[3]
            for spec in subset_specs
        ]
        subset_results = _ordered_process_map(
            _strict_rebase_task,
            payloads,
            rule,
            progress=progress,
            progress_label="多边形分区组合计算",
        )
        for spec, candidate in zip(
            subset_specs,
            subset_results,
        ):
            if candidate is None:
                continue
            (
                mask,
                member_groups,
                member_uids,
                _payload,
            ) = spec
            candidates[mask] = (
                component_projector.to_metric(
                    candidate.output_geometry
                ).area,
                _WorkingGroup(
                    member_uids=member_uids,
                    source_geometry=candidate.source_geometry,
                    output_geometry=candidate.output_geometry,
                    method=(
                        f"{candidate.method}+局部集合划分"
                    ),
                    changed=True,
                    repaired=any(
                        group.repaired
                        for group in member_groups
                    ),
                ),
            )

        best_cost: dict[int, float] = {0: 0.0}
        best_group_count: dict[int, int] = {0: 0}
        best_partition: dict[int, list[int]] = {0: []}
        for covered_mask in range(full_mask + 1):
            if covered_mask not in best_cost:
                continue
            remaining = full_mask ^ covered_mask
            if remaining == 0:
                continue
            first_bit = remaining & -remaining
            for candidate_mask, (
                area_m2,
                _group,
            ) in candidates.items():
                if (
                    not candidate_mask & first_bit
                    or candidate_mask & covered_mask
                ):
                    continue
                new_mask = covered_mask | candidate_mask
                new_cost = (
                    best_cost[covered_mask]
                    + area_m2
                )
                new_group_count = (
                    best_group_count[covered_mask] + 1
                )
                previous_cost = best_cost.get(new_mask)
                previous_group_count = best_group_count.get(
                    new_mask,
                    math.inf,
                )
                if (
                    previous_cost is None
                    or new_cost < previous_cost - 0.01
                    or (
                        abs(new_cost - previous_cost)
                        <= 0.01
                        and new_group_count
                        < previous_group_count
                    )
                ):
                    best_cost[new_mask] = new_cost
                    best_group_count[
                        new_mask
                    ] = new_group_count
                    best_partition[new_mask] = (
                        best_partition[covered_mask]
                        + [candidate_mask]
                    )
        selected_masks = best_partition.get(full_mask)
        if selected_masks is None:
            return None
        singleton_cost = sum(
            candidates[1 << index][0]
            for index in range(local_count)
        )
        if (
            best_cost[full_mask]
            >= singleton_cost
            - _MINIMUM_AREA_SAVING_M2
        ):
            selected_masks = [
                1 << index
                for index in range(local_count)
            ]
        selected_groups = [
            candidates[mask][1]
            for mask in selected_masks
        ]
        optimized_groups.extend(selected_groups)
        fusion_operations += (
            local_count - len(selected_groups)
        )
        _notify(
            progress,
            component_number,
            len(components),
            (
                f"多边形局部全局分区 "
                f"{component_number}/{len(components)}："
                f"{local_count} 个分片，"
                f"评估 {len(subset_specs)} 个 2/3 片组合，"
                f"输出 {len(selected_groups)} 个面"
            ),
        )
    optimized_groups.sort(
        key=lambda group: min(group.member_uids)
    )
    return optimized_groups, fusion_operations


def _multi_start_polygon_fusion(
    dataset: VectorDataset,
    parts: Sequence[_SourcePart],
    initial_groups: Sequence[_WorkingGroup],
    rule: RuleConfig,
    progress: ProgressCallback | None,
) -> tuple[list[_WorkingGroup], int, int]:
    """Compare two greedy fusion basins before committing to deep search.

    The largest immediate saving is not guaranteed to produce the smallest
    final partition. Run both the safe absolute-saving path and a
    saving-per-complexity path that tolerates the former 5 m projection error
    only while choosing groups. Rebuild that grouping as strict exact chains,
    fully converge both paths, reject any path whose final geometry fails
    production validation, then keep the smaller result.
    """

    strategies = (
        ("safe_absolute", "绝对节省路径"),
        (
            "complexity_first_feasible",
            "复杂度首可行分组+严格重链",
        ),
    )[: rule.optimization_path_limit]
    candidates: list[
        tuple[
            float,
            int,
            list[_WorkingGroup],
            int,
            int,
            str,
        ]
    ] = []
    for strategy_number, (strategy, label) in enumerate(
        strategies,
        start=1,
    ):
        _notify(
            progress,
            strategy_number - 1,
            len(strategies),
            (
                f"正在计算融合多起点 "
                f"{strategy_number}/{len(strategies)}：{label}"
            ),
        )
        path_groups, fusion_count = _greedy_area_saving_fusion(
            dataset,
            parts,
            initial_groups,
            rule,
            progress,
            pruning_strategy=strategy,
        )
        if strategy == "complexity_first_feasible":
            path_groups = _strict_rebase_relaxed_groups(
                dataset,
                parts,
                path_groups,
                rule,
                progress,
            )
        path_deep_count = 0
        if rule.deep_optimize:
            path_groups, path_deep_count = _deep_optimize_groups(
                dataset,
                path_groups,
                rule,
                progress,
            )
        path_groups = [
            _normalize_source_crs_topology(group)
            for group in path_groups
        ]
        validation_error: RuntimeError | None = None
        invalid_group: _WorkingGroup | None = None
        for group in path_groups:
            try:
                _validate_group(
                    dataset,
                    group,
                    group.output_geometry,
                    rule,
                )
            except RuntimeError as error:
                validation_error = error
                invalid_group = group
                break
        if validation_error is not None:
            source_labels = ",".join(
                str(uid)
                for uid in (
                    invalid_group.member_uids
                    if invalid_group is not None
                    else ()
                )
            )
            _notify(
                progress,
                strategy_number,
                len(strategies),
                (
                    f"融合多起点 {strategy_number}/"
                    f"{len(strategies)} 已淘汰："
                    f"来源分片 {source_labels}；"
                    f"{validation_error}"
                ),
            )
            continue
        area_km2 = _groups_total_area_km2(
            dataset,
            path_groups,
        )
        candidates.append(
            (
                area_km2,
                len(path_groups),
                path_groups,
                fusion_count,
                path_deep_count,
                label,
            )
        )
        _notify(
            progress,
            strategy_number,
            len(strategies),
            (
                f"融合多起点 {strategy_number}/"
                f"{len(strategies)} 完成："
                f"{len(path_groups)} 个面，{area_km2:.3f} km²"
            ),
        )

    if not candidates:
        raise RuntimeError(
            "所有融合搜索路径均未通过最终硬约束校验"
        )

    (
        _preview_area,
        _group_count,
        selected_groups,
        fusion_count,
        deep_count,
        selected_label,
    ) = min(candidates, key=lambda item: (item[0], item[1]))
    selected_groups = [
        replace(
            group,
            method=f"{group.method}+{selected_label}",
        )
        for group in selected_groups
    ]
    _notify(
        progress,
        1,
        1,
        f"已选择 {selected_label} 并完成深度缩面",
    )
    return selected_groups, fusion_count, deep_count


def _original_feature_reports(
    dataset: VectorDataset,
    rule: RuleConfig,
) -> list[FeatureReport]:
    reports: list[FeatureReport] = []
    for feature in dataset.features:
        prepared, repaired = _prepare_input_geometry(
            feature.geometry,
            rule.repair_invalid,
            feature.source_index,
        )
        projector = _LocalProjector(dataset.crs, prepared)
        metrics = _metrics(projector.to_metric(prepared))
        reports.append(
            FeatureReport(
                index=feature.source_index,
                status="原始",
                changed=False,
                repaired=repaired,
                before=metrics,
                after=metrics,
                source_indices=[feature.source_index],
                source_labels=[str(feature.source_index)],
            )
        )
    return reports


def _group_report(
    dataset: VectorDataset,
    parts_by_uid: dict[int, _SourcePart],
    group: _WorkingGroup,
) -> FeatureReport:
    member_parts = [
        parts_by_uid[uid]
        for uid in group.member_uids
    ]
    projector = _LocalProjector(
        dataset.crs,
        group.source_geometry,
    )
    before = _metrics(projector.to_metric(group.source_geometry))
    after = _metrics(projector.to_metric(group.output_geometry))
    labels = [part.source_label for part in member_parts]
    parent_indices = [
        part.parent_feature_index
        for part in member_parts
    ]
    if len(group.member_uids) > 1:
        status = "已融合优化"
    elif "深度缩面" in group.method:
        status = "已深度缩面"
    elif group.changed:
        status = "已修改"
    elif group.repaired:
        status = "已修复"
    else:
        status = "已达标"
    note = (
        f"来源分片 {','.join(labels)}；方法={group.method}；"
        "每个输出为单一多边形，至少 4 个有效转角"
    )
    return FeatureReport(
        index=min(group.member_uids),
        status=status,
        changed=group.changed,
        repaired=group.repaired,
        before=before,
        after=after,
        note=note,
        source_indices=parent_indices,
        source_labels=labels,
    )


def _validate_group(
    dataset: VectorDataset,
    group: _WorkingGroup,
    geometry: BaseGeometry,
    rule: RuleConfig,
) -> None:
    if not isinstance(geometry, Polygon):
        raise RuntimeError("输出包含非单一 Polygon 几何")
    if not geometry.is_valid or geometry.interiors:
        raise RuntimeError("输出包含无效面或孔洞")
    projector = _LocalProjector(
        dataset.crs,
        group.source_geometry,
    )
    source_metric = projector.to_metric(group.source_geometry)
    output_metric = projector.to_metric(geometry)
    metrics = _metrics(output_metric)
    if not (
        _meets(metrics, rule)
        or (
            isinstance(group.source_geometry, Point)
            and _point_square_meets(metrics, rule)
        )
    ):
        raise RuntimeError(
            "输出未满足面积、严格边长或至少 4 个有效转角的硬约束"
        )
    uncovered_m2 = source_metric.difference(
        output_metric.buffer(0.002)
    ).area
    if uncovered_m2 > 1e-6:
        raise RuntimeError(
            f"输出未完整覆盖来源范围，遗漏 {uncovered_m2:.6f} m²"
        )


def _properties_for_group(
    dataset: VectorDataset,
    parts_by_uid: dict[int, _SourcePart],
    group: _WorkingGroup,
    report: FeatureReport,
    group_number: int,
    matched_area_fields: Sequence[str],
    rule: RuleConfig,
) -> dict[str, Any]:
    first_part = parts_by_uid[group.member_uids[0]]
    properties = dict(first_part.properties)
    for field_name in matched_area_fields:
        field = next(
            (
                item
                for item in dataset.fields
                if item.name == field_name
            ),
            None,
        )
        decimals = field.decimal if field else 6
        properties[field_name] = round(
            report.after.area_km2,
            decimals,
        )
    if rule.add_audit_fields:
        source_text = ",".join(report.source_labels)
        properties.update(
            {
                "VR_A_KM2": round(report.after.area_km2, 6),
                "VR_ADD_KM2": round(
                    max(
                        0.0,
                        report.after.area_km2
                        - report.before.area_km2,
                    ),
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
                "VR_COUNT": len(group.member_uids),
                "VR_GROUP": group_number,
                "VR_SOURCE": source_text[:254],
                "VR_METHOD": group.method[:80],
                "VR_EDIT": _edit_state(report),
            }
        )
    return properties


def _complete_partition_path(
    dataset: VectorDataset,
    rule: RuleConfig,
    progress: ProgressCallback | None,
    path_number: int,
    path_total: int,
    path_spec: tuple[str, list[_WorkingGroup], int],
) -> tuple[
    float,
    int,
    list[_WorkingGroup],
    int,
    int,
    str,
] | None:
    """Finish one deterministic path; independent paths may run concurrently."""

    path_label, path_groups, path_fusion_count = path_spec
    _notify(
        progress,
        path_number - 1,
        path_total,
        (
            f"并行优化路径 {path_number}/{path_total}："
            f"{path_label}"
        ),
    )

    def path_progress(
        current: int,
        total: int,
        message: str,
    ) -> None:
        _notify(
            progress,
            current,
            total,
            f"{path_label}｜{message}",
        )

    path_deep_count = 0
    if rule.deep_optimize:
        path_groups, path_deep_count = _deep_optimize_groups(
            dataset,
            path_groups,
            rule,
            path_progress if progress is not None else None,
        )
    path_groups = [
        _normalize_source_crs_topology(group)
        for group in path_groups
    ]
    try:
        for group in path_groups:
            _validate_group(
                dataset,
                group,
                group.output_geometry,
                rule,
            )
    except RuntimeError as error:
        _notify(
            progress,
            path_number,
            path_total,
            (
                f"分区路径 {path_number}/{path_total} "
                f"已淘汰：{error}"
            ),
        )
        return None
    path_area_km2 = _groups_total_area_km2(
        dataset,
        path_groups,
    )
    _notify(
        progress,
        path_number,
        path_total,
        (
            f"分区路径 {path_number}/{path_total} 完成："
            f"{len(path_groups)} 个面，"
            f"{path_area_km2:.3f} km²"
        ),
    )
    return (
        path_area_km2,
        len(path_groups),
        path_groups,
        path_fusion_count,
        path_deep_count,
        path_label,
    )


def process_optimized_vector(
    dataset: VectorDataset,
    output_path: str | Path,
    rule: RuleConfig,
    *,
    write_report: bool,
    progress: ProgressCallback | None,
) -> ProcessResult:
    """Run the unchanged search with one persistent, shared worker pool."""

    global _SHARED_PROCESS_EXECUTOR
    global _SHARED_TASK_CACHE_HITS
    global _SHARED_TASK_CACHE_MISSES
    worker_count = _parallel_worker_limit(rule)
    if worker_count <= 1:
        _notify(
            progress,
            0,
            1,
            "省电调度：使用 1 个计算进程",
        )
        return _process_optimized_vector_impl(
            dataset,
            output_path,
            rule,
            write_report=write_report,
            progress=progress,
        )
    if _SHARED_PROCESS_EXECUTOR is not None:
        return _process_optimized_vector_impl(
            dataset,
            output_path,
            rule,
            write_report=write_report,
            progress=progress,
        )
    _notify(
        progress,
        0,
        1,
        f"加速调度：启用 {worker_count} 个常驻计算进程",
    )
    with ProcessPoolExecutor(
        max_workers=worker_count,
        mp_context=multiprocessing.get_context("spawn"),
    ) as executor:
        _SHARED_PROCESS_EXECUTOR = executor
        with _SHARED_TASK_LOCK:
            _SHARED_TASK_FUTURES.clear()
            _SHARED_TASK_CACHE_HITS = 0
            _SHARED_TASK_CACHE_MISSES = 0
        try:
            result = _process_optimized_vector_impl(
                dataset,
                output_path,
                rule,
                write_report=write_report,
                progress=progress,
            )
            _notify(
                progress,
                1,
                1,
                (
                    "确定性任务复用："
                    f"{_SHARED_TASK_CACHE_HITS} 次命中 / "
                    f"{_SHARED_TASK_CACHE_MISSES} 次新计算"
                ),
            )
            return result
        finally:
            _SHARED_PROCESS_EXECUTOR = None
            with _SHARED_TASK_LOCK:
                _SHARED_TASK_FUTURES.clear()


def _process_optimized_vector_impl(
    dataset: VectorDataset,
    output_path: str | Path,
    rule: RuleConfig,
    *,
    write_report: bool,
    progress: ProgressCallback | None,
) -> ProcessResult:
    """Production minimum-area pipeline for strict 3/5 km edge rules."""

    parts = _flatten_source_parts(dataset, rule)
    parts_by_uid = {part.uid: part for part in parts}
    groups, baseline_reports, baseline_area_km2 = _baseline_groups(
        dataset,
        parts,
        rule,
        progress,
    )
    point_fusion = _optimal_small_point_fusion(
        dataset,
        parts,
        groups,
        rule,
        progress,
    )
    if point_fusion is not None:
        groups, fusion_count = point_fusion
        groups, deep_count = _deep_optimize_groups(
            dataset,
            groups,
            rule,
            progress,
        )
    else:
        if rule.optimization_path_limit == 1:
            _notify(
                progress,
                1,
                1,
                (
                    "快捷均衡：跳过局部组合穷举，"
                    "直接进入单路径经济融合"
                ),
            )
            polygon_partition = None
        else:
            polygon_partition = _optimal_small_polygon_partition(
                dataset,
                parts,
                groups,
                rule,
                progress,
            )
        if polygon_partition is not None:
            partition_groups, partition_fusion_count = (
                polygon_partition
            )
            path_specs: list[
                tuple[
                    str,
                    list[_WorkingGroup],
                    int,
                ]
            ] = [
                (
                    "局部全局分区直缩路径",
                    list(partition_groups),
                    partition_fusion_count,
                )
            ]
            if rule.optimization_path_limit >= 2:
                (
                    post_partition_groups,
                    post_partition_fusions,
                ) = _greedy_area_saving_fusion(
                    dataset,
                    parts,
                    partition_groups,
                    rule,
                    progress,
                    pruning_strategy="safe_absolute",
                )
                if post_partition_fusions:
                    path_specs.append(
                        (
                            "局部全局分区后二次融合路径",
                            post_partition_groups,
                            (
                                partition_fusion_count
                                + post_partition_fusions
                            ),
                        )
                    )
            if (
                rule.optimization_path_limit >= 3
                or len(path_specs)
                < rule.optimization_path_limit
            ):
                (
                    legacy_safe_groups,
                    legacy_safe_fusions,
                ) = _greedy_area_saving_fusion(
                    dataset,
                    parts,
                    groups,
                    rule,
                    progress,
                    pruning_strategy="safe_absolute",
                )
                path_specs.append(
                    (
                        "原始单片安全融合保底路径",
                        legacy_safe_groups,
                        legacy_safe_fusions,
                    )
                )
            if rule.optimization_path_limit == 1:
                _notify(
                    progress,
                    1,
                    1,
                    (
                        "快捷均衡：使用局部全局分区主路径，"
                        "跳过两条极致搜索路径"
                    ),
                )

            path_jobs = [
                (
                    dataset,
                    rule,
                    progress,
                    path_number,
                    len(path_specs),
                    path_spec,
                )
                for path_number, path_spec in enumerate(
                    path_specs,
                    start=1,
                )
            ]
            if (
                len(path_jobs) > 1
                and _parallel_worker_limit(rule) > 1
            ):
                with ThreadPoolExecutor(
                    max_workers=len(path_jobs),
                    thread_name_prefix="vector-path",
                ) as path_executor:
                    path_results = list(
                        path_executor.map(
                            lambda job: _complete_partition_path(
                                *job
                            ),
                            path_jobs,
                        )
                    )
            else:
                path_results = [
                    _complete_partition_path(*job)
                    for job in path_jobs
                ]
            path_candidates = [
                result
                for result in path_results
                if result is not None
            ]
            if not path_candidates:
                raise RuntimeError(
                    "所有局部分区路径均未通过最终硬约束校验"
                )
            (
                _selected_area_km2,
                _selected_group_count,
                groups,
                fusion_count,
                deep_count,
                selected_path_label,
            ) = min(
                path_candidates,
                key=lambda item: (item[0], item[1]),
            )
            groups = [
                replace(
                    group,
                    method=(
                        f"{group.method}+{selected_path_label}"
                    ),
                )
                for group in groups
            ]
            _notify(
                progress,
                1,
                1,
                (
                    f"已按最终采购总面积选择"
                    f"{selected_path_label}"
                ),
            )
        else:
            (
                groups,
                fusion_count,
                deep_count,
            ) = _multi_start_polygon_fusion(
                dataset,
                parts,
                groups,
                rule,
                progress,
            )

    original_reports = _original_feature_reports(dataset, rule)
    matched_area_fields = (
        _matching_area_fields(dataset, original_reports)
        if rule.update_matching_area_fields
        else []
    )
    reports: list[FeatureReport] = []
    processed: list[VectorFeature] = []
    final_area_km2 = 0.0
    for group_number, group in enumerate(groups, start=1):
        _validate_group(
            dataset,
            group,
            group.output_geometry,
            rule,
        )
        report = _group_report(dataset, parts_by_uid, group)
        properties = _properties_for_group(
            dataset,
            parts_by_uid,
            group,
            report,
            group_number,
            matched_area_fields,
            rule,
        )
        processed.append(
            VectorFeature(
                geometry=group.output_geometry,
                properties=properties,
                source_index=group_number,
            )
        )
        reports.append(report)
        final_area_km2 += report.after.area_km2

    fields: list[FieldSpec] = list(dataset.fields)
    if rule.add_audit_fields:
        fields = _ensure_audit_fields(fields)
    output_dataset = replace(
        dataset,
        source_path=Path(output_path),
        features=processed,
        fields=fields,
        geometry_kind="polygon",
    )
    _notify(
        progress,
        len(groups),
        len(groups),
        "正在写入并重新读取校验每个输出分片",
    )
    written_path, backup_path = write_vector(
        output_dataset,
        output_path,
    )

    written = read_vector(written_path)
    if len(written.features) != len(groups):
        raise RuntimeError("写盘后输出要素数量发生变化")
    for group, feature in zip(groups, written.features):
        _validate_group(dataset, group, feature.geometry, rule)

    report_path: Path | None = None
    if write_report:
        report_path = written_path.with_name(
            f"{written_path.stem}_质检报告.csv"
        )
        _write_report(report_path, reports)

    changed_parent_indices: set[int] = set()
    for group, report in zip(groups, reports):
        if report.changed:
            changed_parent_indices.update(
                parts_by_uid[uid].parent_feature_index
                for uid in group.member_uids
            )
    _notify(
        progress,
        len(groups),
        len(groups),
        "处理完成：面积、严格边长、有效转角和覆盖均已复检",
    )
    return ProcessResult(
        output_path=written_path,
        report_path=report_path,
        backup_path=backup_path,
        feature_count=len(processed),
        changed_count=len(changed_parent_indices),
        repaired_count=sum(part.repaired for part in parts),
        reports=reports,
        updated_area_fields=list(matched_area_fields),
        input_feature_count=len(dataset.features),
        output_feature_count=len(processed),
        merged_group_count=sum(
            len(group.member_uids) > 1
            for group in groups
        ),
        input_part_count=len(parts),
        deep_optimized_group_count=deep_count,
        area_saved_by_optimization_km2=max(
            0.0,
            baseline_area_km2 - final_area_km2,
        ),
    )
