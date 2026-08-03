from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from vector_rule_tool.latest_backend import (
    _constraint_config,
    process_minimum_cover,
)
from vector_rule_tool.models import RuleConfig


class LatestMinimumCoverTests(unittest.TestCase):
    def test_area_only_rule_has_no_hidden_edge_or_width_constraint(self) -> None:
        config = _constraint_config(
            RuleConfig(
                min_side_km=0.0,
                min_width_km=0.0,
                min_area_km2=300.0,
            )
        )
        self.assertEqual(config.design_edge_m, 0.0)
        self.assertEqual(config.design_width_m, 0.0)
        self.assertGreater(config.candidate_scale_m, 0.0)

    def test_line_input_becomes_strict_covering_polygon(self) -> None:
        with tempfile.TemporaryDirectory(prefix="latest_cover_line_") as folder:
            root = Path(folder)
            source = root / "line.geojson"
            output = root / "line_output.shp"
            source.write_text(
                json.dumps(
                    {
                        "type": "FeatureCollection",
                        "features": [
                            {
                                "type": "Feature",
                                "properties": {"name": "line"},
                                "geometry": {
                                    "type": "LineString",
                                    "coordinates": [
                                        [116.0, 39.0],
                                        [116.08, 39.025],
                                    ],
                                },
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            events: list[tuple[int, int, str]] = []
            result = process_minimum_cover(
                source,
                output,
                RuleConfig(
                    min_side_km=3.0,
                    min_width_km=3.0,
                    min_area_km2=25.0,
                    merge_nearby=False,
                    cover_search_level=0,
                ),
                write_report=False,
                progress=lambda current, total, message: events.append(
                    (current, total, message)
                ),
            )
            report = result.reports[0]
            self.assertTrue(output.exists())
            self.assertGreaterEqual(report.after.area_km2 + 1e-8, 25.0)
            self.assertGreaterEqual(report.after.min_edge_km + 1e-8, 3.0)
            self.assertGreaterEqual(report.after.width_km + 1e-8, 3.0)
            self.assertGreaterEqual(report.after.vertex_count, 4)
            self.assertGreaterEqual(
                report.after.min_part_effective_corner_count,
                4,
            )
            self.assertLessEqual(result.uncovered_measure, 0.001)
            self.assertEqual(events[-1][0], events[-1][1])
            self.assertIn("处理完成", events[-1][2])


if __name__ == "__main__":
    unittest.main()
