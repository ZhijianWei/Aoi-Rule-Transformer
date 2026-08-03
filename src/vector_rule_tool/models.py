from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from pyproj import CRS
from shapely.geometry.base import BaseGeometry


MODE_BUFFER = "buffer"
MODE_REGULARIZED = "regularized"
MODE_RECTANGLE = "rectangle"
MODE_SQUARE = "square"
VALID_MODES = {MODE_BUFFER, MODE_REGULARIZED, MODE_RECTANGLE, MODE_SQUARE}

OPTIMIZATION_PROFILE_FAST = "fast"
OPTIMIZATION_PROFILE_BALANCED = "balanced"
OPTIMIZATION_PROFILE_EXTREME = "extreme"
OPTIMIZATION_PROFILE_SETTINGS: dict[
    str,
    dict[str, bool | int],
] = {
    OPTIMIZATION_PROFILE_FAST: {
        "deep_optimize": False,
        "deep_top_count": 0,
        "deep_anneal_iterations": 0,
        "deep_rounds": 1,
        "optimization_path_limit": 1,
        "deep_stagnation_patience": 1,
        "maximum_fusion_rounds": 6,
        "maximum_fusion_candidates_per_round": 4,
        "maximum_fusion_candidate_vertices": 160,
        "cover_search_level": 0,
    },
    OPTIMIZATION_PROFILE_BALANCED: {
        "deep_optimize": True,
        "deep_top_count": 1000,
        "deep_anneal_iterations": 80,
        "deep_rounds": 8,
        "optimization_path_limit": 1,
        "deep_stagnation_patience": 2,
        "maximum_fusion_rounds": 12,
        "maximum_fusion_candidates_per_round": 8,
        "maximum_fusion_candidate_vertices": 240,
        "cover_search_level": 1,
    },
    OPTIMIZATION_PROFILE_EXTREME: {
        "deep_optimize": True,
        "deep_top_count": 1000,
        "deep_anneal_iterations": 400,
        "deep_rounds": 50,
        "optimization_path_limit": 3,
        "deep_stagnation_patience": 5,
        "maximum_fusion_rounds": 0,
        "maximum_fusion_candidates_per_round": 0,
        "maximum_fusion_candidate_vertices": 0,
        "cover_search_level": 2,
    },
}


def optimization_profile_settings(
    profile: str,
) -> dict[str, bool | int]:
    try:
        return dict(OPTIMIZATION_PROFILE_SETTINGS[profile])
    except KeyError as exc:
        raise ValueError(f"不支持的优化强度: {profile}") from exc


@dataclass(frozen=True)
class RuleConfig:
    """Thresholds and geometry transformation behaviour."""

    min_side_km: float = 0.0
    min_area_km2: float = 0.0
    extra_buffer_km: float = 0.0
    mode: str = MODE_REGULARIZED
    only_noncompliant: bool = True
    repair_invalid: bool = True
    add_audit_fields: bool = True
    update_matching_area_fields: bool = True
    merge_nearby: bool = True
    merge_distance_km: float = 5.0
    merge_only_small: bool = False
    deep_optimize: bool = True
    deep_top_count: int = 1000
    deep_anneal_iterations: int = 400
    deep_rounds: int = 50
    optimization_path_limit: int = 3
    deep_stagnation_patience: int = 5
    maximum_fusion_rounds: int = 0
    maximum_fusion_candidates_per_round: int = 0
    maximum_fusion_candidate_vertices: int = 0
    cover_search_level: int = 2
    maximum_group_parts: int = 8
    maximum_workers: int = 0
    min_width_km: float | None = None
    min_angle_deg: float = 60.0
    coverage_guard_m: float = 5.0

    def validate(self) -> None:
        if self.mode not in VALID_MODES:
            raise ValueError(f"不支持的修改方式: {self.mode}")
        for label, value in (
            ("节点间距目标", self.min_side_km),
            ("最小面积", self.min_area_km2),
            ("额外外扩距离", self.extra_buffer_km),
            ("融合距离", self.merge_distance_km),
            ("覆盖保险距离", self.coverage_guard_m),
        ):
            if value < 0:
                raise ValueError(f"{label}不能为负数")
        if self.min_width_km is not None and self.min_width_km < 0:
            raise ValueError("最小宽度不能为负数")
        if not 0 < self.min_angle_deg < 180:
            raise ValueError("最小内角必须大于 0° 且小于 180°")
        if self.deep_top_count < 0:
            raise ValueError("深度优化数量不能为负数")
        if self.deep_anneal_iterations < 0:
            raise ValueError("深度优化迭代次数不能为负数")
        if self.deep_rounds < 1:
            raise ValueError("深度优化轮数至少为 1")
        if not 1 <= self.optimization_path_limit <= 3:
            raise ValueError("优化路径数量必须在 1–3 之间")
        if self.deep_stagnation_patience < 1:
            raise ValueError("无收益提前停止轮数至少为 1")
        if self.maximum_fusion_rounds < 0:
            raise ValueError("融合轮数上限不能为负数")
        if self.maximum_fusion_candidates_per_round < 0:
            raise ValueError("每轮融合候选上限不能为负数")
        if self.maximum_fusion_candidate_vertices < 0:
            raise ValueError("融合候选节点上限不能为负数")
        if self.cover_search_level not in {0, 1, 2}:
            raise ValueError("覆盖搜索级别必须是 0、1 或 2")
        if self.maximum_group_parts < 2:
            raise ValueError("单个融合组至少允许 2 个来源范围")
        if self.maximum_workers < 0:
            raise ValueError("计算进程数不能为负数")
        if self.maximum_workers > 32:
            raise ValueError("计算进程数不能超过 32")
        if self.min_side_km == 0 and self.min_area_km2 == 0 and self.extra_buffer_km == 0:
            raise ValueError("请至少设置一项大于 0 的节点间距、面积或外扩距离")


@dataclass(frozen=True)
class FieldSpec:
    name: str
    field_type: str = "C"
    size: int = 50
    decimal: int = 0


@dataclass
class VectorFeature:
    geometry: BaseGeometry
    properties: dict[str, Any]
    source_index: int


@dataclass
class VectorDataset:
    source_path: Path
    source_format: str
    crs: CRS
    crs_text: str
    features: list[VectorFeature]
    fields: list[FieldSpec] = field(default_factory=list)
    encoding: str = "utf-8"
    geometry_kind: str = "polygon"


@dataclass(frozen=True)
class GeometryMetrics:
    area_km2: float
    width_km: float
    height_km: float
    min_edge_km: float = 0.0
    max_edge_km: float = 0.0
    mean_edge_km: float = 0.0
    vertex_count: int = 0
    min_part_vertex_count: int = 0
    min_part_effective_corner_count: int = 0

    @property
    def min_side_km(self) -> float:
        return min(self.width_km, self.height_km)


@dataclass
class FeatureReport:
    index: int
    status: str
    changed: bool
    repaired: bool
    before: GeometryMetrics
    after: GeometryMetrics
    applied_buffer_km: float = 0.0
    note: str = ""
    source_indices: list[int] = field(default_factory=list)
    source_labels: list[str] = field(default_factory=list)


@dataclass
class DatasetSummary:
    path: Path
    feature_count: int
    invalid_count: int
    geometry_types: dict[str, int]
    crs_label: str
    min_area_km2: float
    max_area_km2: float
    min_side_km: float
    max_side_km: float
    noncompliant_count: int
    reports: list[FeatureReport]


@dataclass
class ProcessResult:
    output_path: Path
    report_path: Path | None
    backup_path: Path | None
    feature_count: int
    changed_count: int
    repaired_count: int
    reports: list[FeatureReport]
    updated_area_fields: list[str] = field(default_factory=list)
    input_feature_count: int = 0
    output_feature_count: int = 0
    merged_group_count: int = 0
    input_part_count: int = 0
    deep_optimized_group_count: int = 0
    area_saved_by_optimization_km2: float = 0.0
    source_area_km2: float = 0.0
    output_area_km2: float = 0.0
    added_area_km2: float = 0.0
    uncovered_measure: float = 0.0
    uncovered_unit: str = "m2"
    elapsed_seconds: float = 0.0
    preview_path: Path | None = None
    json_report_path: Path | None = None


ProgressCallback = Callable[[int, int, str], None]
