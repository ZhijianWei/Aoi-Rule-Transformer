from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from .gui import run_gui
from .latest_backend import process_minimum_cover
from .models import (
    MODE_REGULARIZED,
    OPTIMIZATION_PROFILE_BALANCED,
    OPTIMIZATION_PROFILE_SETTINGS,
    RuleConfig,
    optimization_profile_settings,
)


PRESET_VALUES = {
    "5km-25km2": (5.0, 25.0),
    "3km-25km2": (3.0, 25.0),
    "300km2": (0.0, 300.0),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="矢量范围规则修改工具")
    parser.add_argument("--headless", action="store_true", help="无界面处理")
    parser.add_argument("--self-test", action="store_true", help="运行打包后自检")
    parser.add_argument("--diagnostics-file", help="自检 JSON 输出路径")
    parser.add_argument("--input", help="输入点/线/面 .shp/.geojson/.kml")
    parser.add_argument("--output", help="输出 .shp/.geojson")
    parser.add_argument("--preset", choices=sorted(PRESET_VALUES), default="5km-25km2")
    parser.add_argument(
        "--mode",
        choices=[MODE_REGULARIZED],
        default=MODE_REGULARIZED,
    )
    parser.add_argument("--min-side-km", type=float)
    parser.add_argument("--min-width-km", type=float)
    parser.add_argument("--min-area-km2", type=float)
    parser.add_argument("--min-angle-deg", type=float, default=60.0)
    parser.add_argument("--coverage-guard-m", type=float, default=5.0)
    parser.add_argument("--extra-buffer-km", type=float, default=0.0)
    parser.add_argument("--merge-distance-km", type=float, default=5.0)
    parser.add_argument("--no-merge", action="store_true")
    parser.add_argument(
        "--merge-only-small",
        action="store_true",
        help="只允许融合原面积未达标的小范围",
    )
    parser.add_argument(
        "--merge-all",
        action="store_true",
        help="兼容旧参数：允许融合所有范围（现已是默认行为）",
    )
    parser.add_argument("--no-deep-optimize", action="store_true")
    parser.add_argument(
        "--optimization-profile",
        choices=sorted(OPTIMIZATION_PROFILE_SETTINGS),
        default=OPTIMIZATION_PROFILE_BALANCED,
        help="优化强度：fast/balanced/extreme",
    )
    parser.add_argument("--deep-top-count", type=int)
    parser.add_argument("--deep-iterations", type=int)
    parser.add_argument("--deep-rounds", type=int)
    parser.add_argument("--optimization-path-limit", type=int)
    parser.add_argument("--deep-stagnation-patience", type=int)
    parser.add_argument("--maximum-fusion-rounds", type=int)
    parser.add_argument(
        "--maximum-fusion-candidates-per-round",
        type=int,
    )
    parser.add_argument(
        "--maximum-fusion-candidate-vertices",
        type=int,
    )
    parser.add_argument("--cover-search-level", type=int)
    parser.add_argument("--maximum-group-parts", type=int, default=8)
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="计算进程数；0=自动（最多 24）",
    )
    parser.add_argument("--all-features", action="store_true", help="包络模式下规则化所有要素")
    parser.add_argument("--no-report", action="store_true")
    parser.add_argument("--no-audit-fields", action="store_true")
    parser.add_argument("--no-update-area-fields", action="store_true")
    parser.add_argument(
        "--progress",
        action="store_true",
        help="在命令行持续输出优化阶段和路径淘汰原因",
    )
    return parser


def _console_progress(
    current: int,
    total: int,
    message: str,
) -> None:
    print(
        f"[{current}/{total}] {message}",
        file=sys.stderr,
        flush=True,
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.self_test:
        return _self_test(Path(args.diagnostics_file).resolve() if args.diagnostics_file else None)
    if not args.headless:
        run_gui()
        return 0
    if not args.input or not args.output:
        raise SystemExit("--headless 需要同时指定 --input 和 --output")

    preset_side, preset_area = PRESET_VALUES[args.preset]
    optimization = optimization_profile_settings(
        args.optimization_profile
    )
    effective_side = (
        preset_side if args.min_side_km is None else args.min_side_km
    )
    rule = RuleConfig(
        min_side_km=effective_side,
        min_width_km=(
            effective_side
            if args.min_width_km is None
            else args.min_width_km
        ),
        min_area_km2=preset_area if args.min_area_km2 is None else args.min_area_km2,
        min_angle_deg=args.min_angle_deg,
        coverage_guard_m=args.coverage_guard_m,
        extra_buffer_km=args.extra_buffer_km,
        mode=args.mode,
        only_noncompliant=not args.all_features,
        add_audit_fields=not args.no_audit_fields,
        update_matching_area_fields=not args.no_update_area_fields,
        merge_nearby=not args.no_merge,
        merge_distance_km=args.merge_distance_km,
        merge_only_small=args.merge_only_small and not args.merge_all,
        deep_optimize=(
            bool(optimization["deep_optimize"])
            and not args.no_deep_optimize
        ),
        deep_top_count=(
            int(optimization["deep_top_count"])
            if args.deep_top_count is None
            else args.deep_top_count
        ),
        deep_anneal_iterations=(
            int(optimization["deep_anneal_iterations"])
            if args.deep_iterations is None
            else args.deep_iterations
        ),
        deep_rounds=(
            int(optimization["deep_rounds"])
            if args.deep_rounds is None
            else args.deep_rounds
        ),
        optimization_path_limit=(
            int(optimization["optimization_path_limit"])
            if args.optimization_path_limit is None
            else args.optimization_path_limit
        ),
        deep_stagnation_patience=(
            int(optimization["deep_stagnation_patience"])
            if args.deep_stagnation_patience is None
            else args.deep_stagnation_patience
        ),
        maximum_fusion_rounds=(
            int(optimization["maximum_fusion_rounds"])
            if args.maximum_fusion_rounds is None
            else args.maximum_fusion_rounds
        ),
        maximum_fusion_candidates_per_round=(
            int(
                optimization[
                    "maximum_fusion_candidates_per_round"
                ]
            )
            if args.maximum_fusion_candidates_per_round is None
            else args.maximum_fusion_candidates_per_round
        ),
        maximum_fusion_candidate_vertices=(
            int(
                optimization[
                    "maximum_fusion_candidate_vertices"
                ]
            )
            if args.maximum_fusion_candidate_vertices is None
            else args.maximum_fusion_candidate_vertices
        ),
        cover_search_level=(
            int(optimization["cover_search_level"])
            if args.cover_search_level is None
            else args.cover_search_level
        ),
        maximum_group_parts=args.maximum_group_parts,
        maximum_workers=args.workers,
    )
    result = process_minimum_cover(
        args.input,
        args.output,
        rule,
        write_report=not args.no_report,
        progress=_console_progress if args.progress else None,
    )
    print(
        json.dumps(
            {
                "ok": True,
                "output": str(result.output_path),
                "report": str(result.report_path) if result.report_path else None,
                "backup": str(result.backup_path) if result.backup_path else None,
                "input_feature_count": result.input_feature_count,
                "output_feature_count": result.output_feature_count,
                "merged_group_count": result.merged_group_count,
                "input_part_count": result.input_part_count,
                "deep_optimized_group_count": (
                    result.deep_optimized_group_count
                ),
                "area_saved_by_optimization_km2": (
                    result.area_saved_by_optimization_km2
                ),
                "source_area_km2": result.source_area_km2,
                "output_area_km2": result.output_area_km2,
                "added_area_km2": result.added_area_km2,
                "uncovered_measure": result.uncovered_measure,
                "uncovered_unit": result.uncovered_unit,
                "elapsed_seconds": result.elapsed_seconds,
                "changed_count": result.changed_count,
                "updated_area_fields": result.updated_area_fields,
                "optimization_profile": (
                    args.optimization_profile
                ),
            },
            ensure_ascii=False,
        )
    )
    return 0


def _self_test(diagnostics_file: Path | None) -> int:
    diagnostics: dict[str, object]
    try:
        with tempfile.TemporaryDirectory(prefix="vector_rule_selftest_") as folder:
            root = Path(folder)
            source = root / "input.kml"
            output = root / "output.shp"
            source.write_text(
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
                "<Placemark><name>自检点</name><Point>"
                "<coordinates>116.0,39.0,0</coordinates>"
                "</Point></Placemark></Document></kml>",
                encoding="utf-8",
            )
            result = process_minimum_cover(
                source,
                output,
                RuleConfig(
                    min_side_km=5.0,
                    min_width_km=5.0,
                    min_area_km2=25.0,
                ),
                write_report=True,
            )
            report = result.reports[0]
            ok = (
                output.exists()
                and result.report_path is not None
                and result.report_path.exists()
                and report.after.area_km2 + 1e-8 >= 25.0
                and report.after.min_edge_km + 1e-7 >= 5.0
                and report.after.width_km + 1e-7 >= 5.0
                and report.after.vertex_count >= 4
                and report.after.min_part_effective_corner_count >= 4
                and result.uncovered_measure <= 0.001
            )
            diagnostics = {
                "ok": ok,
                "area_km2": report.after.area_km2,
                "min_edge_km": report.after.min_edge_km,
                "minimum_width_km": report.after.width_km,
                "vertex_count": report.after.vertex_count,
                "effective_corner_count": (
                    report.after.min_part_effective_corner_count
                ),
                "uncovered_measure": result.uncovered_measure,
                "uncovered_unit": result.uncovered_unit,
            }
    except Exception as exc:
        diagnostics = {"ok": False, "error": repr(exc)}
    if diagnostics_file:
        diagnostics_file.parent.mkdir(parents=True, exist_ok=True)
        diagnostics_file.write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if diagnostics.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
