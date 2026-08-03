from __future__ import annotations

import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from shapely.geometry import Polygon

from scripts import procurement_aoi_min_cover as minimum_cover
from vector_rule_tool.latest_backend import (
    _constraint_config,
    _worker_count,
    process_minimum_cover,
)
from vector_rule_tool.models import RuleConfig


class LatestMinimumCoverTests(unittest.TestCase):
    def test_parallel_candidate_generation_preserves_exact_result(self) -> None:
        source = Polygon(
            [
                (0.0, 0.0),
                (15_000.0, 0.0),
                (15_000.0, 4_000.0),
                (9_000.0, 4_000.0),
                (9_000.0, 12_000.0),
                (0.0, 12_000.0),
            ]
        )
        config = minimum_cover.ConstraintConfig(local_search_passes=2)
        required = minimum_cover._required_cover_source(source, config)
        serial = minimum_cover.optimize_cover(
            required,
            config,
            search_level="fast",
        )
        with ThreadPoolExecutor(max_workers=2) as executor:
            parallel = minimum_cover.optimize_cover(
                required,
                config,
                search_level="fast",
                candidate_executor=executor,
            )
        self.assertTrue(serial[0].equals_exact(parallel[0], 0.0))
        self.assertEqual(serial[1], parallel[1])
        self.assertEqual(serial[2], parallel[2])
        self.assertEqual(serial[3], parallel[3])

    def test_fast_violation_penalty_matches_full_metrics_formula(self) -> None:
        polygon = Polygon(
            [
                (0.0, 0.0),
                (2_000.0, 0.0),
                (5_000.0, 1_000.0),
                (4_000.0, 5_000.0),
                (0.0, 4_000.0),
            ]
        )
        config = minimum_cover.ConstraintConfig()
        metrics = minimum_cover._candidate_metrics(polygon, config)
        expected = sum(
            (
                max(0.0, config.design_edge_m - edge)
                / config.design_edge_m
            )
            ** 2
            for edge in minimum_cover._edge_lengths(polygon)
        ) + sum(
            (
                max(0.0, config.design_angle_deg - angle)
                / config.design_angle_deg
            )
            ** 2
            for angle in minimum_cover._interior_angles(polygon)
        ) + max(
            0,
            config.minimum_effective_corners - metrics.effective_corner_count,
        )
        self.assertAlmostEqual(
            minimum_cover._violation_penalty(polygon, config),
            expected,
            places=15,
        )

    def test_worker_count_is_bounded_by_tasks_cpu_and_memory_cap(self) -> None:
        with patch("vector_rule_tool.latest_backend.os.cpu_count", return_value=32):
            self.assertEqual(_worker_count(RuleConfig(5, 25), 20), 2)
            self.assertEqual(
                _worker_count(RuleConfig(5, 25, maximum_workers=4), 20),
                2,
            )
            self.assertEqual(_worker_count(RuleConfig(5, 25), 3), 2)
        with patch("vector_rule_tool.latest_backend.os.cpu_count", return_value=2):
            self.assertEqual(_worker_count(RuleConfig(5, 25), 8), 2)
        with patch("vector_rule_tool.latest_backend.os.cpu_count", return_value=1):
            self.assertEqual(_worker_count(RuleConfig(5, 25), 8), 1)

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
