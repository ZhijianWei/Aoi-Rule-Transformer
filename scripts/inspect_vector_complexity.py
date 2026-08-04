from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from vector_rule_tool.vector_io import read_vector  # noqa: E402
from scripts import procurement_aoi_min_cover as minimum_cover  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    rows: list[dict[str, object]] = []
    for path in args.paths:
        dataset = read_vector(path.resolve())
        groups = minimum_cover._build_initial_groups(dataset)
        features: list[dict[str, object]] = []
        for index, feature in enumerate(dataset.features, start=1):
            geometry = feature.geometry
            part_vertex_counts = [
                len(part.exterior.coords) - 1
                for part in (
                    [geometry]
                    if geometry.geom_type == "Polygon"
                    else list(getattr(geometry, "geoms", []))
                )
                if part.geom_type == "Polygon"
            ]
            features.append(
                {
                    "index": index,
                    "geometry_type": geometry.geom_type,
                    "parts": len(part_vertex_counts),
                    "vertices": sum(part_vertex_counts),
                    "maximum_part_vertices": max(part_vertex_counts, default=0),
                    "valid": geometry.is_valid,
                }
            )
        rows.append(
            {
                "path": str(path.resolve()),
                "crs": dataset.crs.to_string(),
                "geometry_kind": dataset.geometry_kind,
                "feature_count": len(dataset.features),
                "total_vertices": sum(int(row["vertices"]) for row in features),
                "maximum_feature_vertices": max(
                    (int(row["vertices"]) for row in features),
                    default=0,
                ),
                "metric_parts": [
                    {
                        "label": group.source_labels[0],
                        "area_km2": group.source.area / 1_000_000.0,
                        "minimum_width_km": (
                            minimum_cover._minimum_caliper_width(group.source)
                            / 1_000.0
                        ),
                        "vertices": (
                            len(group.source.exterior.coords) - 1
                            if group.source.geom_type == "Polygon"
                            else 1
                        ),
                        "simplified_vertices": {
                            str(tolerance): (
                                len(
                                    group.source.simplify(
                                        tolerance,
                                        preserve_topology=True,
                                    ).exterior.coords
                                )
                                - 1
                                if group.source.geom_type == "Polygon"
                                else 1
                            )
                            for tolerance in (25, 50, 100, 200, 400)
                        },
                    }
                    for group in groups
                ],
                "features": features,
            }
        )
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
