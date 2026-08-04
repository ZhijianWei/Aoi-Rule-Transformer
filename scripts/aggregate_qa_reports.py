from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    reports = sorted(root.rglob("*_质检报告.json"))
    if not reports:
        raise RuntimeError(f"No QA reports found under {root}")

    rows: list[dict[str, object]] = []
    for path in reports:
        report = json.loads(path.read_text(encoding="utf-8"))
        constraints = report["constraints"]
        minimum_area = float(
            constraints["minimum_area_km2_per_output"]
        )
        minimum_edge = float(constraints["minimum_edge_km"])
        minimum_width = float(constraints["minimum_width_km"])
        minimum_angle = float(
            constraints["minimum_interior_angle_deg"]
        )
        minimum_vertices = int(constraints["minimum_vertices"])
        minimum_corners = int(
            constraints["minimum_effective_corners"]
        )
        row = {
            "name": path.name.removesuffix("_质检报告.json"),
            "input_parts": report["input_geometry_part_count"],
            "output_features": report["output_feature_count"],
            "source_groups": [
                str(output_row["source_labels"]).split(",")
                for output_row in report["rows"]
            ],
            "required_area_km2": minimum_area,
            "required_edge_km": minimum_edge,
            "required_width_km": minimum_width,
            "required_angle_deg": minimum_angle,
            "source_area_km2": report["source_sum_area_km2"],
            "output_area_km2": report["output_sum_area_km2"],
            "added_area_km2": report["sum_added_area_km2"],
            "minimum_area_km2": report["minimum_output_area_km2"],
            "minimum_edge_km": report["minimum_output_edge_km"],
            "minimum_width_km": report["minimum_output_width_km"],
            "minimum_angle_deg": report["minimum_output_angle_deg"],
            "minimum_vertices": report["minimum_output_vertices"],
            "minimum_effective_corners": report["minimum_effective_corners"],
            "uncovered_measure": report["global_spatial_uncovered_measure"],
            "uncovered_unit": report["global_spatial_uncovered_unit"],
            "elapsed_seconds": report["elapsed_seconds"],
            "passed": report["all_outputs_passed"],
        }
        if not (
            bool(row["passed"])
            and float(row["minimum_area_km2"]) + 1e-6 >= minimum_area
            and float(row["minimum_edge_km"]) + 1e-6 >= minimum_edge
            and float(row["minimum_width_km"]) + 1e-6 >= minimum_width
            and float(row["minimum_angle_deg"]) + 1e-6 >= minimum_angle
            and int(row["minimum_vertices"]) >= minimum_vertices
            and int(row["minimum_effective_corners"]) >= minimum_corners
            and float(row["uncovered_measure"]) <= 0.001
            and all(
                bool(output_row["passed"])
                and bool(output_row["valid"])
                and int(output_row["holes"]) == 0
                for output_row in report["rows"]
            )
        ):
            raise RuntimeError(f"QA failed for {path}")
        rows.append(row)

    json_path = root / "汇总质检.json"
    csv_path = root / "汇总质检.csv"
    json_path.write_text(
        json.dumps(rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
