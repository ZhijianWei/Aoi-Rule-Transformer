from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "src"
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

from vector_rule_tool.vector_io import read_vector  # noqa: E402


METRIC_KEYS = (
    "input_feature_count",
    "output_feature_count",
    "source_sum_area_km2",
    "output_sum_area_km2",
    "sum_added_area_km2",
    "minimum_output_area_km2",
    "minimum_output_edge_km",
    "minimum_output_width_km",
    "minimum_output_angle_deg",
    "minimum_output_vertices",
    "minimum_effective_corners",
    "global_spatial_uncovered_measure",
    "all_outputs_passed",
)


def _report_for(shapefile: Path) -> dict[str, object]:
    matches = sorted(shapefile.parent.glob(f"{shapefile.stem}_*报告.json"))
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one JSON QA report beside {shapefile}, found {len(matches)}"
        )
    return json.loads(matches[0].read_text(encoding="utf-8"))


def _feature_key(feature, fallback: int) -> str:
    value = feature.properties.get("MC_SRCS")
    return str(value) if value not in {None, ""} else str(fallback)


def compare_pair(label: str, baseline: Path, optimized: Path) -> dict[str, object]:
    baseline_dataset = read_vector(baseline)
    optimized_dataset = read_vector(optimized)
    baseline_features = {
        _feature_key(feature, index): feature
        for index, feature in enumerate(baseline_dataset.features, start=1)
    }
    optimized_features = {
        _feature_key(feature, index): feature
        for index, feature in enumerate(optimized_dataset.features, start=1)
    }
    feature_keys_equal = baseline_features.keys() == optimized_features.keys()
    feature_rows: list[dict[str, object]] = []
    for key in sorted(baseline_features.keys() | optimized_features.keys()):
        first = baseline_features.get(key)
        second = optimized_features.get(key)
        feature_rows.append(
            {
                "source_key": key,
                "present_in_both": first is not None and second is not None,
                "geometry_exact": (
                    first is not None
                    and second is not None
                    and first.geometry.equals_exact(second.geometry, 0.0)
                ),
                "geometry_topologically_equal": (
                    first is not None
                    and second is not None
                    and first.geometry.equals(second.geometry)
                ),
                "properties_exact": (
                    first is not None
                    and second is not None
                    and first.properties == second.properties
                ),
            }
        )

    baseline_report = _report_for(baseline)
    optimized_report = _report_for(optimized)
    metric_rows: dict[str, dict[str, object]] = {}
    metrics_equal = True
    for key in METRIC_KEYS:
        old_value = baseline_report[key]
        new_value = optimized_report[key]
        if isinstance(old_value, (int, float)) and not isinstance(old_value, bool):
            equal = math.isclose(
                float(old_value),
                float(new_value),
                rel_tol=0.0,
                abs_tol=1e-9,
            )
            delta = float(new_value) - float(old_value)
        else:
            equal = old_value == new_value
            delta = None
        metrics_equal = metrics_equal and equal
        metric_rows[key] = {
            "baseline": old_value,
            "optimized": new_value,
            "delta": delta,
            "equal": equal,
        }

    baseline_seconds = float(baseline_report["elapsed_seconds"])
    optimized_seconds = float(optimized_report["elapsed_seconds"])
    return {
        "label": label,
        "baseline_shapefile": str(baseline),
        "optimized_shapefile": str(optimized),
        "baseline_elapsed_seconds": baseline_seconds,
        "optimized_elapsed_seconds": optimized_seconds,
        "seconds_saved": baseline_seconds - optimized_seconds,
        "speedup_percent": (
            (baseline_seconds - optimized_seconds) / baseline_seconds * 100.0
        ),
        "feature_keys_equal": feature_keys_equal,
        "all_geometries_exact": feature_keys_equal
        and all(bool(row["geometry_exact"]) for row in feature_rows),
        "all_properties_exact": feature_keys_equal
        and all(bool(row["properties_exact"]) for row in feature_rows),
        "all_qa_metrics_equal": metrics_equal,
        "features": feature_rows,
        "qa_metrics": metric_rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare v3 rule outputs for speed and exact geometry equality."
    )
    parser.add_argument(
        "--pair",
        action="append",
        nargs=3,
        metavar=("LABEL", "BASELINE_SHP", "OPTIMIZED_SHP"),
        required=True,
    )
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()

    comparisons = [
        compare_pair(label, Path(baseline), Path(optimized))
        for label, baseline, optimized in args.pair
    ]
    result = {
        "all_geometries_exact": all(
            bool(item["all_geometries_exact"]) for item in comparisons
        ),
        "all_properties_exact": all(
            bool(item["all_properties_exact"]) for item in comparisons
        ),
        "all_qa_metrics_equal": all(
            bool(item["all_qa_metrics_equal"]) for item in comparisons
        ),
        "comparisons": comparisons,
    }
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(rendered, encoding="utf-8")
    print(rendered)
    return 0 if all(result.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
