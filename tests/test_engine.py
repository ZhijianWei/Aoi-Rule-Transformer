from __future__ import annotations

import json
import math
import tempfile
import unittest
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import patch

import shapefile
from pyproj import CRS
from shapely.geometry import MultiPolygon, Point, Polygon, box, shape

from vector_rule_tool.engine import (
    _apply_rule,
    _edge_spacing_meets,
    _maximum_turn_angle_degrees,
    _metrics,
    _refine_equilateral_cover_area,
    analyze_vector,
    process_vector,
)
from vector_rule_tool.gui import (
    DEFAULT_ADD_AUDIT_FIELDS,
    DEFAULT_MERGE_NEARBY,
    DEFAULT_MERGE_ONLY_SMALL,
    DEFAULT_OPTIMIZATION_LABEL,
    DEFAULT_PERFORMANCE_LABEL,
    DEFAULT_REPAIR_INVALID,
    DEFAULT_WRITE_REPORT,
    OPTIMIZATION_PROFILES,
    PERFORMANCE_WORKERS,
    _OverallProgressTracker,
)
from vector_rule_tool.models import (
    MODE_RECTANGLE,
    MODE_SQUARE,
    OPTIMIZATION_PROFILE_BALANCED,
    OPTIMIZATION_PROFILE_EXTREME,
    OPTIMIZATION_PROFILE_FAST,
    RuleConfig,
    optimization_profile_settings,
)
from vector_rule_tool.optimized_pipeline import (
    _deep_restart_seed,
    _ordered_process_map,
    _parallel_worker_limit,
    _remaining_optimistic_saving_upper_bound,
    _split_component_by_weak_mst_links,
)
import vector_rule_tool.optimized_pipeline as optimized_pipeline


def write_test_shapefile(path: Path, geometries: list, *, names: list[str] | None = None) -> None:
    writer = shapefile.Writer(str(path), shapeType=shapefile.POLYGON, encoding="utf-8")
    writer.field("name", "C", size=40)
    writer.field("mj", "N", size=18, decimal=6)
    for index, geometry in enumerate(geometries):
        writer.shape(geometry.__geo_interface__)
        writer.record((names or [f"feature-{i}" for i in range(len(geometries))])[index], 0.0)
    writer.close()
    path.with_suffix(".prj").write_text(CRS.from_epsg(3857).to_wkt(), encoding="utf-8")
    path.with_suffix(".cpg").write_text("UTF-8", encoding="ascii")


def write_test_point_shapefile(path: Path, points: list[Point]) -> None:
    writer = shapefile.Writer(str(path), shapeType=shapefile.POINT, encoding="utf-8")
    writer.field("name", "C", size=40)
    for index, point in enumerate(points, start=1):
        writer.point(point.x, point.y)
        writer.record(f"point-{index}")
    writer.close()
    path.with_suffix(".prj").write_text(CRS.from_epsg(3857).to_wkt(), encoding="utf-8")
    path.with_suffix(".cpg").write_text("UTF-8", encoding="ascii")


class GeometryRuleTests(unittest.TestCase):
    def test_simplified_gui_uses_safe_procurement_defaults(self) -> None:
        self.assertEqual(
            PERFORMANCE_WORKERS[DEFAULT_PERFORMANCE_LABEL],
            0,
        )
        self.assertEqual(
            OPTIMIZATION_PROFILES[DEFAULT_OPTIMIZATION_LABEL],
            OPTIMIZATION_PROFILE_BALANCED,
        )
        self.assertTrue(DEFAULT_MERGE_NEARBY)
        self.assertFalse(DEFAULT_MERGE_ONLY_SMALL)
        self.assertTrue(DEFAULT_REPAIR_INVALID)
        self.assertTrue(DEFAULT_ADD_AUDIT_FIELDS)
        self.assertFalse(DEFAULT_WRITE_REPORT)

    def test_optimization_profiles_reduce_search_without_relaxing_rules(
        self,
    ) -> None:
        fast = optimization_profile_settings(
            OPTIMIZATION_PROFILE_FAST
        )
        balanced = optimization_profile_settings(
            OPTIMIZATION_PROFILE_BALANCED
        )
        extreme = optimization_profile_settings(
            OPTIMIZATION_PROFILE_EXTREME
        )
        self.assertFalse(fast["deep_optimize"])
        self.assertLess(
            int(balanced["deep_rounds"]),
            int(extreme["deep_rounds"]),
        )
        self.assertLess(
            int(balanced["deep_anneal_iterations"]),
            int(extreme["deep_anneal_iterations"]),
        )
        self.assertEqual(
            balanced["optimization_path_limit"],
            1,
        )
        self.assertEqual(
            extreme["optimization_path_limit"],
            3,
        )

    def test_optimization_path_and_stagnation_limits_are_validated(
        self,
    ) -> None:
        with self.assertRaisesRegex(ValueError, "优化路径数量"):
            RuleConfig(
                5,
                25,
                optimization_path_limit=0,
            ).validate()
        with self.assertRaisesRegex(ValueError, "提前停止轮数"):
            RuleConfig(
                5,
                25,
                deep_stagnation_patience=0,
            ).validate()

    def test_overall_progress_is_visible_monotonic_and_only_finishes_on_success(
        self,
    ) -> None:
        tracker = _OverallProgressTracker()
        values = [
            tracker.update(0, 1, "加速调度：启用 24 个常驻计算进程"),
            tracker.update(4, 10, "严格等边基线计算：已完成 4/10 个计算任务"),
            tracker.update(1, 3, "并行优化路径 1/3：路径一"),
            tracker.update(5, 10, "路径一｜深度缩面第 4/50 轮计算：已完成 5/10 个计算任务"),
            tracker.update(1, 3, "分区路径 1/3 完成：10 个面"),
            tracker.update(1, 1, "正在写入并重新读取校验每个输出分片"),
            tracker.update(1, 1, "处理完成：面积、严格边长、有效转角和覆盖均已复检"),
        ]
        self.assertEqual(values, sorted(values))
        self.assertLess(values[-1], 100)
        self.assertEqual(tracker.complete(), 100.0)

    def test_identical_parallel_tasks_share_one_future(self) -> None:
        class InlineExecutor:
            def __init__(self) -> None:
                self.submit_count = 0

            def submit(self, task, payload):
                self.submit_count += 1
                future: Future = Future()
                future.set_result(task(payload))
                return future

        executor = InlineExecutor()
        previous = optimized_pipeline._SHARED_PROCESS_EXECUTOR
        optimized_pipeline._SHARED_PROCESS_EXECUTOR = executor
        optimized_pipeline._SHARED_TASK_FUTURES.clear()
        try:
            results = _ordered_process_map(
                abs,
                [-7, -7, -3],
                RuleConfig(5, 25, maximum_workers=4),
            )
        finally:
            optimized_pipeline._SHARED_PROCESS_EXECUTOR = previous
            optimized_pipeline._SHARED_TASK_FUTURES.clear()
        self.assertEqual(results, [7, 7, 3])
        self.assertEqual(executor.submit_count, 2)

    def test_parallel_worker_limit_uses_requested_or_balanced_auto_count(
        self,
    ) -> None:
        with patch(
            "vector_rule_tool.optimized_pipeline.os.cpu_count",
            return_value=32,
        ):
            self.assertEqual(
                _parallel_worker_limit(
                    RuleConfig(5, 25, maximum_workers=0)
                ),
                24,
            )
            self.assertEqual(
                _parallel_worker_limit(
                    RuleConfig(5, 25, maximum_workers=4)
                ),
                4,
            )
            self.assertEqual(
                _parallel_worker_limit(
                    RuleConfig(5, 25, maximum_workers=1)
                ),
                1,
            )

    def test_parallel_worker_limit_is_validated(self) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "计算进程数不能超过",
        ):
            RuleConfig(
                5,
                25,
                maximum_workers=33,
            ).validate()

    def test_fusion_pruning_uses_largest_remaining_absolute_saving(self) -> None:
        descriptors = [
            {"optimistic_saving_m2": 12_000.0},
            {"optimistic_saving_m2": 2_000.0},
            {"optimistic_saving_m2": 30_000.0},
        ]
        self.assertEqual(
            _remaining_optimistic_saving_upper_bound(
                descriptors,
                1,
            ),
            30_000.0,
        )

    def test_deep_search_restarts_seed_cycle_after_five_rounds(self) -> None:
        self.assertEqual(
            _deep_restart_seed(3, 1),
            _deep_restart_seed(3, 6),
        )
        self.assertNotEqual(
            _deep_restart_seed(3, 1),
            _deep_restart_seed(3, 2),
        )

    def test_large_polygon_component_is_cut_at_weak_mst_bridge(self) -> None:
        chunks = _split_component_by_weak_mst_links(
            [0, 1, 2, 3, 4, 5],
            {
                (0, 1): 100.0,
                (1, 2): 100.0,
                (2, 3): 7_000.0,
                (3, 4): 100.0,
                (4, 5): 100.0,
            },
            3,
        )
        self.assertEqual(
            chunks,
            [[0, 1, 2], [3, 4, 5]],
        )

    def test_exact_edge_check_rejects_legacy_five_metre_error(self) -> None:
        metrics = _metrics(box(0.0, 0.0, 4_995.0, 4_995.0))
        self.assertFalse(_edge_spacing_meets(metrics, 5.0))

    def test_regularized_cover_meets_node_edge_and_area_and_contains_original(self) -> None:
        original = box(0, 0, 1000, 1000)
        output, report = _apply_rule(original, CRS.from_epsg(3857), RuleConfig(5, 25), 1)
        self.assertTrue(report.changed)
        self.assertGreaterEqual(
            report.after.area_km2 + 1e-8,
            25,
        )
        self.assertAlmostEqual(report.after.min_edge_km, 5, places=6)
        self.assertAlmostEqual(report.after.max_edge_km, 5, places=6)
        self.assertGreaterEqual(report.after.vertex_count, 4)
        self.assertGreaterEqual(
            report.after.min_part_effective_corner_count,
            4,
        )
        self.assertTrue(output.buffer(1e-7).covers(original))

    def test_compliant_buffer_feature_is_not_changed(self) -> None:
        centre_x = 500000.0
        centre_y = 500000.0
        original = Polygon(
            [
                (
                    centre_x + 5000.0 * math.cos(math.tau * index / 6.0),
                    centre_y + 5000.0 * math.sin(math.tau * index / 6.0),
                )
                for index in range(6)
            ]
        )
        output, report = _apply_rule(original, CRS.from_epsg(32631), RuleConfig(5, 25), 1)
        self.assertFalse(report.changed)
        self.assertTrue(output.equals_exact(original, 0.0))
        self.assertEqual(report.status, "已达标")

    def test_triangle_is_never_accepted_as_final_polygon(self) -> None:
        original = Polygon(
            [
                (0.0, 0.0),
                (5000.0, 0.0),
                (2500.0, 5000.0 * math.sqrt(3.0) / 2.0),
            ]
        )

        output, report = _apply_rule(
            original,
            CRS.from_epsg(3857),
            RuleConfig(5, 0),
            1,
        )

        self.assertTrue(report.changed)
        self.assertTrue(output.covers(original))
        self.assertGreaterEqual(report.after.min_part_vertex_count, 4)
        self.assertGreaterEqual(len(output.exterior.coords) - 1, 4)
        self.assertAlmostEqual(report.after.min_edge_km, 5.0, places=6)
        self.assertAlmostEqual(report.after.max_edge_km, 5.0, places=6)

    def test_near_collinear_padding_does_not_disguise_a_triangle(self) -> None:
        pseudo_triangle = Polygon(
            [
                (0.0, 0.0),
                (5000.0, 0.0),
                (10000.0, 0.0),
                (5000.0, 5000.0),
            ]
        )

        metrics = _metrics(pseudo_triangle)

        self.assertEqual(metrics.min_part_vertex_count, 4)
        self.assertEqual(
            metrics.min_part_effective_corner_count,
            3,
        )

    def test_tiny_triangle_at_large_coordinates_gets_stable_square(self) -> None:
        tiny_triangle = Polygon(
            [
                (651369.2829357674, 3733660.6542842328),
                (651369.0595988715, 3733660.7473564534),
                (651369.0297449750, 3733660.7598610140),
            ]
        )

        output, report = _apply_rule(
            tiny_triangle,
            CRS.from_epsg(32650),
            RuleConfig(5, 25),
            1,
        )

        self.assertTrue(output.buffer(1e-7).covers(tiny_triangle))
        self.assertGreaterEqual(
            report.after.area_km2 + 1e-8,
            25.0,
        )
        self.assertGreaterEqual(
            report.after.min_part_effective_corner_count,
            4,
        )
        self.assertAlmostEqual(
            report.after.min_edge_km,
            5.0,
            places=6,
        )
        self.assertAlmostEqual(
            report.after.max_edge_km,
            5.0,
            places=6,
        )

    def test_rectangle_and_square_modes(self) -> None:
        original = box(0, 0, 1000, 2000)
        rectangle, rectangle_report = _apply_rule(
            original,
            CRS.from_epsg(3857),
            RuleConfig(5, 25, mode=MODE_RECTANGLE),
            1,
        )
        square, square_report = _apply_rule(
            original,
            CRS.from_epsg(3857),
            RuleConfig(5, 25, mode=MODE_SQUARE),
            1,
        )
        self.assertTrue(rectangle.covers(original))
        self.assertTrue(square.covers(original))
        self.assertGreaterEqual(rectangle_report.after.area_km2, 25 - 1e-6)
        self.assertAlmostEqual(square_report.after.width_km, square_report.after.height_km, places=6)
        self.assertGreaterEqual(square_report.after.min_side_km, 5 - 1e-6)

    def test_every_output_edge_is_exact_close_and_has_no_spikes(self) -> None:
        original = Polygon(
            [
                (0, 0),
                (20000, 0),
                (20000, 4000),
                (8000, 4000),
                (8000, 12000),
                (0, 12000),
            ]
        )

        output, report = _apply_rule(
            original,
            CRS.from_epsg(3857),
            RuleConfig(5, 25),
            1,
        )

        self.assertTrue(output.buffer(1).covers(original))
        self.assertLess(
            output.boundary.hausdorff_distance(original.boundary),
            5000 * 0.75,
        )
        self.assertLessEqual(_maximum_turn_angle_degrees(output), 150)
        self.assertAlmostEqual(report.after.min_edge_km, 5, places=6)
        self.assertAlmostEqual(report.after.max_edge_km, 5, places=6)
        self.assertTrue(_edge_spacing_meets(report.after, 5))

    def test_equal_edge_local_refinement_reduces_area_without_breaking_rules(self) -> None:
        angles = [0, 20, 80, 140, 180, 200, 260, 320]
        points = [(0.0, 0.0)]
        x = 0.0
        y = 0.0
        for angle in angles[:-1]:
            x += 5000.0 * math.cos(math.radians(angle))
            y += 5000.0 * math.sin(math.radians(angle))
            points.append((x, y))
        initial = Polygon(points)
        source = initial.centroid.buffer(100.0)

        refined = _refine_equilateral_cover_area(
            initial,
            source,
            5000.0,
            25_001_000.0,
        )

        refined_metrics = _metrics(refined)
        self.assertLess(refined.area, initial.area)
        self.assertGreaterEqual(refined.area, 25_001_000.0 - 0.01)
        self.assertTrue(refined.buffer(0.05).covers(source))
        self.assertAlmostEqual(refined_metrics.min_edge_km, 5.0, places=6)
        self.assertAlmostEqual(refined_metrics.max_edge_km, 5.0, places=6)
        self.assertLessEqual(_maximum_turn_angle_degrees(refined), 150.0)

    def test_area_only_rule_is_strictly_greater_than_threshold(self) -> None:
        original = box(0, 0, 1000, 1000)

        output, report = _apply_rule(
            original,
            CRS.from_epsg(3857),
            RuleConfig(0, 300),
            1,
        )

        self.assertTrue(output.covers(original))
        self.assertGreater(report.after.area_km2, 300)
        self.assertLess(report.after.area_km2, 300.01)


class VectorIOTests(unittest.TestCase):
    def test_multipart_input_is_split_and_every_fragment_is_constrained(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "multipart.shp"
            output = root / "result.shp"
            original_parts = [
                box(0, 0, 1000, 1000),
                box(50000, 0, 51000, 1000),
            ]
            write_test_shapefile(
                source,
                [MultiPolygon(original_parts)],
            )

            result = process_vector(
                source,
                output,
                RuleConfig(5, 25, merge_nearby=False),
                write_report=False,
            )

            self.assertEqual(result.input_feature_count, 1)
            self.assertEqual(result.input_part_count, 2)
            self.assertEqual(result.output_feature_count, 2)
            self.assertEqual(len(result.reports), 2)
            for report in result.reports:
                self.assertGreaterEqual(
                    report.after.area_km2 + 1e-8,
                    25.0,
                )
                self.assertGreaterEqual(
                    report.after.min_part_effective_corner_count,
                    4,
                )
                self.assertAlmostEqual(
                    report.after.min_edge_km,
                    5.0,
                    places=6,
                )

    def test_shapefile_round_trip_preserves_attributes_and_adds_audit_fields(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.shp"
            output = root / "result.shp"
            write_test_shapefile(source, [box(0, 0, 1000, 1000)], names=["中文名称"])

            result = process_vector(source, output, RuleConfig(5, 25), write_report=True)

            self.assertTrue(output.exists())
            self.assertTrue(output.with_suffix(".dbf").exists())
            self.assertTrue(output.with_suffix(".prj").exists())
            self.assertTrue(result.report_path and result.report_path.exists())
            reader = shapefile.Reader(str(output), encoding="utf-8")
            record = reader.record(0).as_dict()
            reader.close()
            self.assertEqual(record["name"], "中文名称")
            self.assertIn("VR_A_KM2", record)
            self.assertIn("VR_ADD_KM2", record)
            self.assertIn("VR_S_KM", record)
            self.assertIn("VR_E_KM", record)
            self.assertIn("VR_E_MIN", record)
            self.assertIn("VR_E_MAX", record)
            self.assertIn("VR_VERT", record)
            self.assertIn("VR_COUNT", record)
            self.assertIn("VR_EDIT", record)
            self.assertGreaterEqual(float(record["VR_A_KM2"]), 25)
            self.assertGreater(float(record["VR_ADD_KM2"]), 0)

    def test_shapefile_output_name_may_contain_additional_dots(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.shp"
            output = root / "自定义结果_3.2.shp"
            write_test_shapefile(source, [box(0, 0, 1000, 1000)])

            result = process_vector(
                source,
                output,
                RuleConfig(5, 25),
                write_report=False,
            )

            self.assertEqual(result.output_path, output)
            for suffix in (".shp", ".shx", ".dbf", ".prj", ".cpg"):
                expected = output.with_name(output.stem + suffix)
                self.assertTrue(expected.exists(), expected)

    def test_overwrite_creates_complete_backup(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.shp"
            write_test_shapefile(source, [box(0, 0, 1000, 1000)])
            original_reader = shapefile.Reader(str(source), encoding="utf-8")
            original_shape = shape(original_reader.shape(0).__geo_interface__)
            original_reader.close()

            result = process_vector(source, source, RuleConfig(5, 25), write_report=False)

            self.assertIsNotNone(result.backup_path)
            assert result.backup_path is not None
            self.assertTrue((result.backup_path / "source.shp").exists())
            self.assertTrue((result.backup_path / "source.dbf").exists())
            backup_reader = shapefile.Reader(str(result.backup_path / "source.shp"), encoding="utf-8")
            backup_shape = shape(backup_reader.shape(0).__geo_interface__)
            backup_reader.close()
            new_reader = shapefile.Reader(str(source), encoding="utf-8")
            new_shape = shape(new_reader.shape(0).__geo_interface__)
            new_reader.close()
            self.assertTrue(backup_shape.equals(original_shape))
            self.assertGreater(new_shape.area, original_shape.area)

    def test_geojson_processing_and_analysis(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.geojson"
            output = root / "result.geojson"
            source.write_text(
                json.dumps(
                    {
                        "type": "FeatureCollection",
                        "features": [
                            {
                                "type": "Feature",
                                "geometry": box(116.0, 39.0, 116.005, 39.005).__geo_interface__,
                                "properties": {"name": "A"},
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            rule = RuleConfig(3, 25)
            summary = analyze_vector(source, rule)
            self.assertEqual(summary.feature_count, 1)
            self.assertEqual(summary.noncompliant_count, 1)
            result = process_vector(source, output, rule)
            self.assertTrue(output.exists())
            self.assertGreater(result.reports[0].after.area_km2, 25)

    def test_nearby_small_polygons_fuse_and_cover_both_sources(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.shp"
            output = root / "result.shp"
            originals = [box(0, 0, 1000, 1000), box(7000, 0, 8000, 1000)]
            write_test_shapefile(source, originals)

            result = process_vector(source, output, RuleConfig(3, 25), write_report=False)

            self.assertEqual(result.input_feature_count, 2)
            self.assertEqual(result.output_feature_count, 1)
            self.assertEqual(result.merged_group_count, 1)
            reader = shapefile.Reader(str(output), encoding="utf-8")
            merged = shape(reader.shape(0).__geo_interface__)
            record = reader.record(0).as_dict()
            reader.close()
            self.assertTrue(merged.buffer(0.01).covers(originals[0]))
            self.assertTrue(merged.buffer(0.01).covers(originals[1]))
            self.assertEqual(record["VR_COUNT"], 2)
            self.assertTrue(_edge_spacing_meets(result.reports[0].after, 3))
            self.assertAlmostEqual(result.reports[0].after.mean_edge_km, 3, delta=0.6)

    def test_point_shapefile_generates_minimum_area_exact_edge_polygon(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "points.shp"
            output = root / "result.shp"
            point = Point(100000, 200000)
            write_test_point_shapefile(source, [point])

            result = process_vector(source, output, RuleConfig(5, 25), write_report=False)

            reader = shapefile.Reader(str(output), encoding="utf-8")
            polygon = shape(reader.shape(0).__geo_interface__)
            reader.close()
            self.assertTrue(polygon.covers(point))
            self.assertLess(polygon.centroid.distance(point), 0.1)
            self.assertAlmostEqual(
                result.reports[0].after.area_km2,
                25,
                places=6,
            )
            self.assertAlmostEqual(result.reports[0].after.min_edge_km, 5, places=6)
            self.assertAlmostEqual(result.reports[0].after.max_edge_km, 5, places=6)
            self.assertGreaterEqual(
                result.reports[0].after.min_part_vertex_count,
                4,
            )
            self.assertEqual(result.reports[0].after.vertex_count, 4)

    def test_three_kilometre_point_rule_stays_near_area_floor(self) -> None:
        point = Point(100000, 200000)

        output, report = _apply_rule(
            point,
            CRS.from_epsg(3857),
            RuleConfig(3, 25),
            1,
        )

        self.assertTrue(output.covers(point))
        self.assertGreater(report.after.area_km2, 25)
        self.assertLess(report.after.area_km2, 25.01)
        self.assertAlmostEqual(report.after.min_edge_km, 3, places=6)
        self.assertAlmostEqual(report.after.max_edge_km, 3, places=6)
        self.assertGreaterEqual(
            report.after.min_part_effective_corner_count,
            4,
        )

    def test_nearby_point_squares_fuse_only_when_area_is_saved(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "points.shp"
            output = root / "result.shp"
            points = [
                Point(100000, 200000),
                Point(107000, 200000),
            ]
            write_test_point_shapefile(source, points)

            result = process_vector(
                source,
                output,
                RuleConfig(5, 25, merge_distance_km=8),
                write_report=False,
            )

            self.assertEqual(result.input_feature_count, 2)
            self.assertEqual(result.output_feature_count, 1)
            self.assertEqual(result.merged_group_count, 1)
            reader = shapefile.Reader(str(output), encoding="utf-8")
            polygon = shape(reader.shape(0).__geo_interface__)
            reader.close()
            self.assertTrue(polygon.buffer(0.01).covers(points[0]))
            self.assertTrue(polygon.buffer(0.01).covers(points[1]))
            self.assertGreaterEqual(
                result.reports[0].after.min_part_vertex_count,
                4,
            )
            self.assertAlmostEqual(
                result.reports[0].after.min_edge_km,
                5,
                places=6,
            )
            self.assertAlmostEqual(
                result.reports[0].after.max_edge_km,
                5,
                places=6,
            )
            self.assertGreater(result.reports[0].after.area_km2, 25)
            self.assertLess(result.reports[0].after.area_km2, 50)

    def test_point_kml_can_be_loaded_and_written_as_polygon_shapefile(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "points.kml"
            output = root / "result.shp"
            source.write_text(
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
                "<Placemark><name>测试点</name><Point>"
                "<coordinates>116.0,39.0,0</coordinates>"
                "</Point></Placemark></Document></kml>",
                encoding="utf-8",
            )

            result = process_vector(source, output, RuleConfig(5, 25), write_report=False)

            self.assertEqual(result.output_feature_count, 1)
            reader = shapefile.Reader(str(output), encoding="utf-8")
            self.assertEqual(reader.shapeType, shapefile.POLYGON)
            self.assertEqual(reader.record(0).as_dict()["KML_NAME"], "测试点")
            reader.close()
            self.assertAlmostEqual(result.reports[0].after.min_edge_km, 5, places=6)
            self.assertAlmostEqual(result.reports[0].after.max_edge_km, 5, places=6)
            self.assertAlmostEqual(
                result.reports[0].after.area_km2,
                25,
                places=6,
            )
            self.assertGreaterEqual(
                result.reports[0].after.min_part_vertex_count,
                4,
            )
            self.assertEqual(result.reports[0].after.vertex_count, 4)

    def test_small_point_component_uses_global_minimum_partition(self) -> None:
        coordinates = [
            (119.68367058, 35.58408386),
            (119.73414518, 35.64217722),
            (119.70465440, 35.54487007),
            (119.76647161, 35.52779455),
            (119.91335836, 35.59515251),
            (119.85777959, 35.67857931),
        ]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "points.kml"
            output = root / "result.shp"
            placemarks = "".join(
                (
                    f"<Placemark><name>P{index}</name><Point>"
                    f"<coordinates>{lon},{lat},0</coordinates>"
                    "</Point></Placemark>"
                )
                for index, (lon, lat) in enumerate(
                    coordinates,
                    start=1,
                )
            )
            source.write_text(
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<kml xmlns="http://www.opengis.net/kml/2.2">'
                f"<Document>{placemarks}</Document></kml>",
                encoding="utf-8",
            )

            result = process_vector(
                source,
                output,
                RuleConfig(5, 25, merge_distance_km=8),
                write_report=False,
            )

            self.assertEqual(result.input_part_count, 6)
            self.assertEqual(result.output_feature_count, 2)
            self.assertEqual(result.merged_group_count, 2)
            self.assertLess(
                sum(
                    report.after.area_km2
                    for report in result.reports
                ),
                60.0,
            )
            for report in result.reports:
                self.assertGreaterEqual(
                    report.after.min_part_effective_corner_count,
                    4,
                )
                self.assertGreaterEqual(
                    report.after.area_km2 + 1e-8,
                    25.0,
                )


if __name__ == "__main__":
    unittest.main()
