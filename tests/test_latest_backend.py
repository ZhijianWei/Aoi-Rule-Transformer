from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from shapely.affinity import translate
from shapely.geometry import Polygon, box
from shapely.geometry import MultiPolygon

from scripts import procurement_aoi_min_cover as minimum_cover
from vector_rule_tool.latest_backend import (
    _constraint_config,
    _worker_count,
    process_minimum_cover,
)
from vector_rule_tool.models import RuleConfig


class LatestMinimumCoverTests(unittest.TestCase):
    @staticmethod
    def _write_polygon_geojson(
        path: Path,
        coordinate_rings: list[list[list[float]]],
    ) -> None:
        path.write_text(
            json.dumps(
                {
                    "type": "FeatureCollection",
                    "features": [
                        {
                            "type": "Feature",
                            "properties": {"name": f"part-{index}"},
                            "geometry": {
                                "type": "Polygon",
                                "coordinates": [ring],
                            },
                        }
                        for index, ring in enumerate(
                            coordinate_rings,
                            start=1,
                        )
                    ],
                }
            ),
            encoding="utf-8",
        )

    def test_adjacent_polygon_chain_is_one_output_even_when_nearby_merge_is_off(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory(prefix="latest_adjacent_chain_") as folder:
            root = Path(folder)
            source = root / "adjacent.geojson"
            output = root / "adjacent_output.shp"
            self._write_polygon_geojson(
                source,
                [
                    [[116.00, 39.00], [116.04, 39.00], [116.04, 39.05], [116.00, 39.05], [116.00, 39.00]],
                    [[116.04, 39.00], [116.08, 39.00], [116.08, 39.05], [116.04, 39.05], [116.04, 39.00]],
                    [[116.08, 39.00], [116.12, 39.00], [116.12, 39.05], [116.08, 39.05], [116.08, 39.00]],
                ],
            )

            result = process_minimum_cover(
                source,
                output,
                RuleConfig(
                    min_side_km=5.0,
                    min_width_km=5.0,
                    min_area_km2=25.0,
                    merge_nearby=False,
                    cover_search_level=0,
                    maximum_workers=1,
                ),
                write_report=False,
            )

            self.assertEqual(result.input_part_count, 3)
            self.assertEqual(result.output_feature_count, 1)
            self.assertEqual(result.reports[0].source_labels, ["1", "2", "3"])
            self.assertLessEqual(result.uncovered_measure, 0.001)

    def test_separate_polygons_remain_separate_when_nearby_merge_is_off(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory(prefix="latest_separate_parts_") as folder:
            root = Path(folder)
            source = root / "separate.geojson"
            output = root / "separate_output.shp"
            self._write_polygon_geojson(
                source,
                [
                    [[116.00, 39.00], [116.04, 39.00], [116.04, 39.05], [116.00, 39.05], [116.00, 39.00]],
                    [[116.20, 39.00], [116.24, 39.00], [116.24, 39.05], [116.20, 39.05], [116.20, 39.00]],
                ],
            )

            result = process_minimum_cover(
                source,
                output,
                RuleConfig(
                    min_side_km=5.0,
                    min_width_km=5.0,
                    min_area_km2=25.0,
                    merge_nearby=False,
                    cover_search_level=0,
                    maximum_workers=1,
                ),
                write_report=False,
            )

            self.assertEqual(result.input_part_count, 2)
            self.assertEqual(result.output_feature_count, 2)

    def test_overlapping_normalized_outputs_are_reoptimized_as_one_group(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory(prefix="latest_output_overlap_") as folder:
            root = Path(folder)
            source = root / "output_overlap.geojson"
            output = root / "output_overlap.shp"
            self._write_polygon_geojson(
                source,
                [
                    [[116.000, 39.000], [116.002, 39.000], [116.002, 39.002], [116.000, 39.002], [116.000, 39.000]],
                    [[116.120, 39.000], [116.122, 39.000], [116.122, 39.002], [116.120, 39.002], [116.120, 39.000]],
                ],
            )

            result = process_minimum_cover(
                source,
                output,
                RuleConfig(
                    min_side_km=5.0,
                    min_width_km=5.0,
                    min_area_km2=300.0,
                    merge_nearby=False,
                    cover_search_level=0,
                    maximum_workers=1,
                ),
                write_report=False,
            )

            self.assertEqual(result.input_part_count, 2)
            self.assertEqual(result.output_feature_count, 1)
            self.assertEqual(result.reports[0].source_labels, ["1", "2"])
            self.assertLessEqual(result.uncovered_measure, 0.001)

    def test_dense_search_proxy_is_smaller_and_still_covers_source(self) -> None:
        points = [
            (
                (10_000.0 + 400.0 * math.sin(index * 0.37))
                * math.cos(2.0 * math.pi * index / 6_000),
                0.8
                * (10_000.0 + 400.0 * math.sin(index * 0.37))
                * math.sin(2.0 * math.pi * index / 6_000),
            )
            for index in range(6_000)
        ]
        source = Polygon(points)
        self.assertIsInstance(source, Polygon)
        self.assertTrue(source.is_valid)
        config = minimum_cover.ConstraintConfig(
            min_edge_m=5_000.0,
            min_width_m=5_000.0,
            min_area_m2=300_000_000.0,
        )
        proxy = minimum_cover._bounded_search_source(source, config)
        self.assertLess(
            minimum_cover._vertex_count(proxy),
            minimum_cover._vertex_count(source),
        )
        self.assertLessEqual(minimum_cover._vertex_count(proxy), 1_600)
        self.assertTrue(proxy.buffer(0.02).covers(source))

        multipart = MultiPolygon(
            [source, translate(source, xoff=25_000.0)]
        )
        multipart_proxy = minimum_cover._bounded_search_source(
            multipart,
            config,
        )
        self.assertLess(
            minimum_cover._vertex_count(multipart_proxy),
            minimum_cover._vertex_count(multipart),
        )
        self.assertLessEqual(
            minimum_cover._vertex_count(multipart_proxy),
            1_600,
        )
        self.assertTrue(multipart_proxy.buffer(0.02).covers(multipart))

    def test_adaptive_requirement_buffer_meets_300_square_kilometres(self) -> None:
        source = box(0.0, 0.0, 10_000.0, 10_000.0)
        config = minimum_cover.ConstraintConfig(
            min_edge_m=5_000.0,
            min_width_m=5_000.0,
            min_area_m2=300_000_000.0,
        )
        result = minimum_cover._minimum_requirement_buffer(source, config)
        self.assertIsNotNone(result)
        assert result is not None
        self.assertGreaterEqual(result.area, config.design_area_m2)
        self.assertGreaterEqual(
            minimum_cover._minimum_caliper_width(result),
            config.design_width_m,
        )
        self.assertTrue(result.buffer(0.02).covers(source))
        self.assertLess(result.area, 300_100_000.0)

    def test_minimum_area_rectangle_prefers_square_over_five_by_sixty_strip(
        self,
    ) -> None:
        source = box(-100.0, -100.0, 100.0, 100.0)
        config = minimum_cover.ConstraintConfig(
            min_edge_m=5_000.0,
            min_width_m=5_000.0,
            min_area_m2=300_000_000.0,
        )

        candidate = minimum_cover._covering_rectangle(
            source,
            0.0,
            config,
        )
        edges = minimum_cover._edge_lengths(candidate)
        short_edge = min(edges)
        long_edge = max(edges)

        self.assertTrue(candidate.covers(source))
        self.assertGreaterEqual(candidate.area, config.design_area_m2)
        self.assertLessEqual(
            candidate.area,
            config.design_area_m2 + 1.0,
        )
        self.assertLessEqual(long_edge / short_edge, 1.001)
        self.assertAlmostEqual(
            long_edge,
            math.sqrt(config.design_area_m2),
            delta=0.1,
        )

    def test_balanced_area_fill_keeps_area_and_shortens_the_longest_edge(
        self,
    ) -> None:
        source = box(0.0, 0.0, 10_000.0, 5_000.0)
        config = minimum_cover.ConstraintConfig(
            min_edge_m=5_000.0,
            min_width_m=5_000.0,
            min_area_m2=300_000_000.0,
        )

        candidate = minimum_cover._covering_rectangle(
            source,
            0.0,
            config,
        )
        edges = minimum_cover._edge_lengths(candidate)

        self.assertTrue(candidate.covers(source))
        self.assertLessEqual(
            candidate.area,
            config.design_area_m2 + 1.0,
        )
        self.assertLess(max(edges), 30_000.0)
        self.assertLessEqual(max(edges) / min(edges), 1.001)

    def test_balanced_area_fill_does_not_clip_intrinsically_long_source(
        self,
    ) -> None:
        source = box(0.0, 0.0, 30_000.0, 2_000.0)
        config = minimum_cover.ConstraintConfig(
            min_edge_m=5_000.0,
            min_width_m=5_000.0,
            min_area_m2=300_000_000.0,
        )

        candidate = minimum_cover._covering_rectangle(
            source,
            0.0,
            config,
        )
        edges = minimum_cover._edge_lengths(candidate)

        self.assertTrue(candidate.covers(source))
        self.assertGreaterEqual(candidate.area, config.design_area_m2)
        self.assertGreaterEqual(max(edges), 30_000.0)
        self.assertLessEqual(max(edges) / min(edges), 3.001)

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

    def test_packaged_onefile_build_avoids_process_pool_deadlock(self) -> None:
        with (
            patch.object(sys, "frozen", True, create=True),
            patch("vector_rule_tool.latest_backend.os.cpu_count", return_value=32),
        ):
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

    def test_latest_backend_reports_progress_inside_output_overlap_fusion(self) -> None:
        with tempfile.TemporaryDirectory(prefix="latest_cover_merge_") as folder:
            root = Path(folder)
            source = root / "nearby.geojson"
            output = root / "nearby_output.shp"
            source.write_text(
                json.dumps(
                    {
                        "type": "FeatureCollection",
                        "features": [
                            {
                                "type": "Feature",
                                "properties": {"name": "a"},
                                "geometry": {
                                    "type": "Polygon",
                                    "coordinates": [[
                                        [116.0, 39.0],
                                        [116.04, 39.0],
                                        [116.04, 39.04],
                                        [116.0, 39.04],
                                        [116.0, 39.0],
                                    ]],
                                },
                            },
                            {
                                "type": "Feature",
                                "properties": {"name": "b"},
                                "geometry": {
                                    "type": "Polygon",
                                    "coordinates": [[
                                        [116.06, 39.0],
                                        [116.10, 39.0],
                                        [116.10, 39.04],
                                        [116.06, 39.04],
                                        [116.06, 39.0],
                                    ]],
                                },
                            },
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
                    min_side_km=5.0,
                    min_width_km=5.0,
                    min_area_km2=300.0,
                    merge_distance_km=5.0,
                    maximum_fusion_rounds=4,
                    maximum_fusion_candidates_per_round=2,
                    cover_search_level=0,
                ),
                write_report=False,
                progress=lambda current, total, message: events.append(
                    (current, total, message)
                ),
            )
            self.assertEqual(result.output_feature_count, 1)
            self.assertTrue(
                any("输出相交强制融合" in event[2] for event in events)
            )
            self.assertLessEqual(result.uncovered_measure, 0.001)


if __name__ == "__main__":
    unittest.main()
