from __future__ import annotations

import json
import math
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Sequence

from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.base import BaseGeometry

from scripts import procurement_aoi_min_cover as minimum_cover

from .models import (
    DatasetSummary,
    FeatureReport,
    GeometryMetrics,
    ProcessResult,
    ProgressCallback,
    RuleConfig,
)
from .vector_io import read_vector, write_vector


def _emit(
    progress: ProgressCallback | None,
    percentage: float,
    message: str,
) -> None:
    if progress is None:
        return
    progress(
        round(max(0.0, min(100.0, percentage)) * 100),
        10_000,
        f"硬覆盖｜{message}",
    )


def _search_level(rule: RuleConfig) -> str:
    return {0: "fast", 1: "balanced", 2: "deep"}.get(
        rule.cover_search_level,
        "balanced",
    )


def _worker_count(rule: RuleConfig, task_count: int) -> int:
    """Choose a bounded number of independent geometry-search workers."""

    if task_count <= 1:
        return 1
    # PyInstaller one-file children must unpack and re-enter the frozen EXE.
    # On dense geometries this has been observed to leave the process pool
    # waiting indefinitely after the worker becomes idle.  Keep the exact same
    # deterministic candidate search in-process for packaged releases.
    if getattr(sys, "frozen", False):
        return 1
    logical_cpus = max(1, os.cpu_count() or 1)
    if rule.maximum_workers > 0:
        requested = min(2, rule.maximum_workers, logical_cpus)
    else:
        # The current deterministic search has two expensive candidate
        # producers that can run ahead of the ordered evaluator.
        requested = min(
            2,
            logical_cpus,
            max(2, math.ceil(logical_cpus / 2)),
        )
    return max(1, min(requested, task_count))


def _optimize_initial_groups(
    groups: list[minimum_cover.WorkGroup],
    config: minimum_cover.ConstraintConfig,
    rule: RuleConfig,
    search_level: str,
    progress: ProgressCallback | None,
) -> list[minimum_cover.WorkGroup]:
    """Optimise independent groups concurrently while preserving their order."""

    task_count = len(groups)
    worker_count = _worker_count(rule, task_count)

    def report_completed(completed: int, group: minimum_cover.WorkGroup) -> None:
        assert group.metrics is not None
        _emit(
            progress,
            5.0 + 49.0 * completed / task_count,
            (
                f"单面优化 {completed}/{task_count} 完成："
                f"来源 {','.join(group.source_labels)}，"
                f"{group.metrics.area_m2 / 1_000_000.0:.3f} km²"
            ),
        )

    def optimize_all(candidate_executor=None) -> None:
        for index, group in enumerate(groups, start=1):
            _emit(
                progress,
                5.0 + 49.0 * (index - 1) / task_count,
                f"单面优化 {index}/{task_count}：来源 {group.source_labels[0]}",
            )
            minimum_cover._optimize_group(
                group,
                config,
                search_level=search_level,
                candidate_executor=candidate_executor,
            )
            report_completed(index, group)

    if worker_count == 1:
        optimize_all()
        return groups

    _emit(
        progress,
        5.0,
        f"启用候选路径并行（{worker_count} 个计算进程）",
    )
    if config.min_edge_m <= 0:
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            optimize_all(executor)
    else:
        with ProcessPoolExecutor(
            max_workers=worker_count,
            mp_context=multiprocessing.get_context("spawn"),
        ) as executor:
            optimize_all(executor)
    return groups


def _constraint_config(rule: RuleConfig) -> minimum_cover.ConstraintConfig:
    width_km = (
        rule.min_side_km
        if rule.min_width_km is None
        else rule.min_width_km
    )
    passes = {0: 2, 1: 3, 2: 5}.get(rule.cover_search_level, 3)
    return minimum_cover.ConstraintConfig(
        min_edge_m=rule.min_side_km * 1_000.0,
        min_width_m=width_km * 1_000.0,
        min_area_m2=rule.min_area_km2 * 1_000_000.0,
        min_interior_angle_deg=rule.min_angle_deg,
        coverage_guard_m=rule.coverage_guard_m,
        local_search_passes=passes,
    )


def _line_lengths(geometry: LineString) -> list[float]:
    points = list(geometry.coords)
    return [
        math.hypot(second[0] - first[0], second[1] - first[1])
        for first, second in zip(points, points[1:])
    ]


def _geometry_metrics(
    geometry: BaseGeometry,
    config: minimum_cover.ConstraintConfig,
) -> GeometryMetrics:
    minimum_x, minimum_y, maximum_x, maximum_y = geometry.bounds
    bounds_width = max(0.0, maximum_x - minimum_x)
    bounds_height = max(0.0, maximum_y - minimum_y)
    if isinstance(geometry, Polygon):
        edges = minimum_cover._edge_lengths(geometry)
        width_m = minimum_cover._minimum_caliper_width(geometry)
        vertex_count = len(geometry.exterior.coords) - 1
        corners = minimum_cover._effective_corner_count(
            geometry,
            config.effective_turn_deg,
        )
        area_m2 = geometry.area
    elif isinstance(geometry, LineString):
        edges = _line_lengths(geometry)
        width_m = 0.0
        vertex_count = len(geometry.coords)
        corners = 0
        area_m2 = 0.0
    elif isinstance(geometry, Point):
        edges = []
        width_m = 0.0
        vertex_count = 1
        corners = 0
        area_m2 = 0.0
    else:
        edges = []
        width_m = 0.0
        vertex_count = 0
        corners = 0
        area_m2 = geometry.area
    return GeometryMetrics(
        area_km2=area_m2 / 1_000_000.0,
        width_km=width_m / 1_000.0,
        height_km=max(bounds_width, bounds_height) / 1_000.0,
        min_edge_km=min(edges, default=0.0) / 1_000.0,
        max_edge_km=max(edges, default=0.0) / 1_000.0,
        mean_edge_km=(sum(edges) / len(edges) / 1_000.0 if edges else 0.0),
        vertex_count=vertex_count,
        min_part_vertex_count=vertex_count,
        min_part_effective_corner_count=corners,
    )


def _after_metrics(
    group: minimum_cover.WorkGroup,
    config: minimum_cover.ConstraintConfig,
) -> GeometryMetrics:
    assert group.polygon is not None
    return _geometry_metrics(group.polygon, config)


def _reports(
    groups: Sequence[minimum_cover.WorkGroup],
    config: minimum_cover.ConstraintConfig,
) -> list[FeatureReport]:
    result: list[FeatureReport] = []
    for index, group in enumerate(groups, start=1):
        merged = len(group.source_labels) > 1
        result.append(
            FeatureReport(
                index=index,
                status="已融合" if merged else "已修改",
                changed=True,
                repaired=False,
                before=_geometry_metrics(group.source, config),
                after=_after_metrics(group, config),
                note=(
                    f"{group.method}；完整覆盖；候选数 "
                    f"{group.candidate_count}"
                ),
                source_indices=list(group.source_indices),
                source_labels=list(group.source_labels),
            )
        )
    return result


def analyze_minimum_cover(
    input_path: str | Path,
    rule: RuleConfig,
    progress: ProgressCallback | None = None,
) -> DatasetSummary:
    rule.validate()
    config = _constraint_config(rule)
    path = Path(input_path).expanduser().resolve()
    _emit(progress, 2.0, "读取输入矢量")
    dataset = read_vector(path)
    groups = minimum_cover._build_initial_groups(dataset)
    reports: list[FeatureReport] = []
    invalid_count = sum(
        1 for feature in dataset.features if not feature.geometry.is_valid
    )
    geometry_types: dict[str, int] = {}
    for feature in dataset.features:
        name = feature.geometry.geom_type
        geometry_types[name] = geometry_types.get(name, 0) + 1

    for index, group in enumerate(groups, start=1):
        metrics = _geometry_metrics(group.source, config)
        if isinstance(group.source, Polygon):
            qualifies, _ = minimum_cover._qualifies(
                group.source,
                group.source,
                config,
                design_margin=False,
            )
        else:
            qualifies = False
        reports.append(
            FeatureReport(
                index=index,
                status="达标" if qualifies else "不达标",
                changed=False,
                repaired=False,
                before=metrics,
                after=metrics,
                note="原始分片规则检查",
                source_indices=list(group.source_indices),
                source_labels=list(group.source_labels),
            )
        )
        _emit(
            progress,
            5.0 + 93.0 * index / len(groups),
            f"检查原始分片 {index}/{len(groups)}",
        )

    areas = [report.before.area_km2 for report in reports]
    widths = [report.before.min_side_km for report in reports]
    _emit(progress, 100.0, "输入检查完成")
    return DatasetSummary(
        path=path,
        feature_count=len(dataset.features),
        invalid_count=invalid_count,
        geometry_types=geometry_types,
        crs_label=f"{dataset.crs.to_string()} | {dataset.geometry_kind}",
        min_area_km2=min(areas, default=0.0),
        max_area_km2=max(areas, default=0.0),
        min_side_km=min(widths, default=0.0),
        max_side_km=max(widths, default=0.0),
        noncompliant_count=sum(
            1 for report in reports if report.status == "不达标"
        ),
        reports=reports,
    )


def _write_json_report(
    path: Path,
    *,
    input_path: Path,
    output_path: Path,
    dataset,
    groups: Sequence[minimum_cover.WorkGroup],
    config: minimum_cover.ConstraintConfig,
    rows: Sequence[dict[str, object]],
    global_uncovered: float,
    global_unit: str,
    global_rows: Sequence[dict[str, object]],
    source_sum_area_km2: float,
    elapsed_seconds: float,
    csv_path: Path,
    preview_path: Path,
    detail_preview_path: Path,
) -> None:
    output_sum_area = sum(float(row["output_area_km2"]) for row in rows)
    report = {
        "algorithm": "minimum-redundancy constrained outer polygon",
        "global_optimum_claimed": False,
        "input": str(input_path),
        "output": str(output_path),
        "crs": dataset.crs.to_string(),
        "constraints": {
            "complete_coverage": True,
            "mandatory_adjacent_polygon_fusion": True,
            "coverage_guard_m": config.coverage_guard_m,
            "minimum_edge_km": config.min_edge_m / 1_000.0,
            "minimum_width_km": config.min_width_m / 1_000.0,
            "minimum_area_km2_per_output": config.min_area_m2 / 1_000_000.0,
            "minimum_interior_angle_deg": config.min_interior_angle_deg,
            "minimum_vertices": config.minimum_vertices,
            "minimum_effective_corners": config.minimum_effective_corners,
            "no_holes": True,
            "no_self_intersection": True,
        },
        "input_feature_count": len(dataset.features),
        "input_geometry_kind": dataset.geometry_kind,
        "input_geometry_part_count": sum(len(minimum_cover._coverage_parts(feature.geometry)) for feature in dataset.features),
        "output_feature_count": len(rows),
        "source_sum_area_km2": source_sum_area_km2,
        "output_sum_area_km2": output_sum_area,
        "sum_added_area_km2": output_sum_area - source_sum_area_km2,
        "minimum_output_area_km2": min(float(row["output_area_km2"]) for row in rows),
        "minimum_output_edge_km": min(float(row["minimum_edge_km"]) for row in rows),
        "minimum_output_width_km": min(float(row["minimum_width_km"]) for row in rows),
        "minimum_output_angle_deg": min(float(row["minimum_interior_angle_deg"]) for row in rows),
        "minimum_output_vertices": min(int(row["vertices"]) for row in rows),
        "minimum_effective_corners": min(int(row["effective_corners"]) for row in rows),
        "global_spatial_uncovered_measure": global_uncovered,
        "global_spatial_uncovered_unit": global_unit,
        "global_spatial_coverage_rows": list(global_rows),
        "all_outputs_passed": all(bool(row["passed"]) for row in rows),
        "elapsed_seconds": elapsed_seconds,
        "validation_csv": str(csv_path),
        "preview_png": str(preview_path),
        "detail_preview_png": str(detail_preview_path),
        "rows": list(rows),
        "methods": [group.method for group in groups],
    }
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def process_minimum_cover(
    input_path: str | Path,
    output_path: str | Path,
    rule: RuleConfig,
    write_report: bool = True,
    progress: ProgressCallback | None = None,
) -> ProcessResult:
    rule.validate()
    started = time.perf_counter()
    input_path = Path(input_path).expanduser().resolve()
    output_path = Path(output_path).expanduser().resolve()
    config = _constraint_config(rule)
    search_level = _search_level(rule)

    _emit(progress, 1.0, "读取点/线/面输入矢量")
    dataset = read_vector(input_path)
    groups = minimum_cover._build_initial_groups(dataset)
    input_part_count = len(groups)
    source_sum_area_km2 = sum(group.source.area for group in groups) / 1_000_000.0
    invalid_count = sum(
        1 for feature in dataset.features if not feature.geometry.is_valid
    )
    _emit(
        progress,
        4.0,
        f"已读取 {len(dataset.features)} 个要素、{input_part_count} 个分片",
    )

    groups = minimum_cover._merge_adjacent_polygon_groups(
        groups,
        dataset.crs,
    )
    adjacent_merged_count = input_part_count - len(groups)
    if adjacent_merged_count > 0:
        _emit(
            progress,
            5.0,
            (
                f"毗邻面强制融合完成：{input_part_count} 个分片归并为 "
                f"{len(groups)} 个连通组"
            ),
        )
    else:
        _emit(progress, 5.0, "未发现需要强制融合的毗邻面")

    groups = _optimize_initial_groups(
        groups,
        config,
        rule,
        search_level,
        progress,
    )

    economic_merge_enabled = (
        rule.merge_nearby and rule.merge_distance_km > 0
    )
    first_overlap_end = 60.0 if economic_merge_enabled else 84.0
    _emit(progress, 54.0, "检查规范输出之间的相交，强制合组后整体重优化")

    def first_overlap_progress(
        current: float,
        total: int,
        message: str,
    ) -> None:
        ratio = current / total if total else 0.0
        _emit(
            progress,
            54.0 + (first_overlap_end - 54.0) * ratio,
            message,
        )

    groups = minimum_cover._merge_overlapping_output_groups(
        groups,
        dataset.crs,
        config,
        search_level=search_level,
        progress_hook=first_overlap_progress,
    )

    if economic_merge_enabled:
        _emit(progress, 61.0, "开始经济融合，仅接受能减少采购总面积的合并")

        def merge_progress(current: int, total: int, message: str) -> None:
            ratio = current / total if total else 0.0
            _emit(progress, 61.0 + 18.0 * ratio, message)

        groups = minimum_cover._merge_groups_if_economic(
            groups,
            dataset.crs,
            config,
            merge_distance_m=rule.merge_distance_km * 1_000.0,
            maximum_group_parts=rule.maximum_group_parts,
            search_level=search_level,
            progress_hook=merge_progress,
            merge_only_small=rule.merge_only_small,
            maximum_rounds_limit=rule.maximum_fusion_rounds,
            maximum_candidates_per_round=(
                rule.maximum_fusion_candidates_per_round
            ),
        )
        _emit(progress, 80.0, "经济融合后再次检查输出相交")

        def final_overlap_progress(
            current: float,
            total: int,
            message: str,
        ) -> None:
            ratio = current / total if total else 0.0
            _emit(progress, 80.0 + 4.0 * ratio, message)

        groups = minimum_cover._merge_overlapping_output_groups(
            groups,
            dataset.crs,
            config,
            search_level=search_level,
            progress_hook=final_overlap_progress,
        )
    _emit(progress, 85.0, f"几何优化完成：准备写入 {len(groups)} 个规范面")

    output_dataset = minimum_cover._output_dataset(dataset, groups)
    if not rule.add_audit_fields:
        output_dataset.fields = list(dataset.fields)
        allowed = {field.name for field in dataset.fields}
        for feature in output_dataset.features:
            feature.properties = {
                key: value
                for key, value in feature.properties.items()
                if key in allowed
            }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    written_path, backup_path = write_vector(output_dataset, output_path)
    _emit(progress, 90.0, "写盘完成，开始逐面严格质检")
    rows, _ = minimum_cover._validate_written_output(
        written_path,
        groups,
        config,
    )
    _emit(progress, 94.0, "逐面质检通过，检查全局空间覆盖")
    global_uncovered, global_unit, global_rows = (
        minimum_cover._validate_global_spatial_coverage(
            dataset,
            written_path,
        )
    )

    report_path: Path | None = None
    json_report_path: Path | None = None
    preview_path: Path | None = None
    detail_preview_path: Path | None = None
    if write_report:
        report_path = written_path.with_name(
            f"{written_path.stem}_质检报告.csv"
        )
        json_report_path = written_path.with_name(
            f"{written_path.stem}_质检报告.json"
        )
        preview_path = written_path.with_name(
            f"{written_path.stem}_覆盖效果.png"
        )
        detail_preview_path = written_path.with_name(
            f"{written_path.stem}_覆盖效果_分面.png"
        )
        minimum_cover._write_csv(report_path, rows)
        _emit(progress, 96.0, "生成质检报告和覆盖效果图")
        written_dataset = read_vector(written_path)
        output_original_parts = [
            minimum_cover._single_polygon(feature.geometry)
            for feature in written_dataset.features
        ]
        output_original_parts = [
            item for item in output_original_parts if item is not None
        ]
        minimum_cover._draw_preview(
            preview_path,
            [
                part
                for feature in dataset.features
                for part in minimum_cover._coverage_parts(feature.geometry)
            ],
            output_original_parts,
        )
        minimum_cover._draw_detail_preview(
            detail_preview_path,
            [group.source_original for group in groups],
            output_original_parts,
            [",".join(group.source_labels) for group in groups],
        )
        _write_json_report(
            json_report_path,
            input_path=input_path,
            output_path=written_path,
            dataset=dataset,
            groups=groups,
            config=config,
            rows=rows,
            global_uncovered=global_uncovered,
            global_unit=global_unit,
            global_rows=global_rows,
            source_sum_area_km2=source_sum_area_km2,
            elapsed_seconds=time.perf_counter() - started,
            csv_path=report_path,
            preview_path=preview_path,
            detail_preview_path=detail_preview_path,
        )

    result_reports = _reports(groups, config)
    output_area_km2 = sum(report.after.area_km2 for report in result_reports)
    _emit(
        progress,
        100.0,
        (
            f"处理完成：输出 {len(groups)} 个面，"
            f"全局未覆盖 {global_uncovered:.6f} {global_unit}"
        ),
    )
    return ProcessResult(
        output_path=written_path,
        report_path=report_path,
        backup_path=backup_path,
        feature_count=len(groups),
        changed_count=len(
            {
                source_index
                for group in groups
                for source_index in group.source_indices
            }
        ),
        repaired_count=invalid_count,
        reports=result_reports,
        input_feature_count=len(dataset.features),
        output_feature_count=len(groups),
        merged_group_count=sum(
            1 for group in groups if len(group.source_labels) > 1
        ),
        input_part_count=input_part_count,
        deep_optimized_group_count=sum(
            1 for group in groups if "local-shrink" in group.method
        ),
        source_area_km2=source_sum_area_km2,
        output_area_km2=output_area_km2,
        added_area_km2=output_area_km2 - source_sum_area_km2,
        uncovered_measure=global_uncovered,
        uncovered_unit=global_unit,
        elapsed_seconds=time.perf_counter() - started,
        preview_path=preview_path,
        json_report_path=json_report_path,
    )
