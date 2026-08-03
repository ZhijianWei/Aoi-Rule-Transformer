from __future__ import annotations

import math
import unittest

from pyproj import CRS
from shapely.geometry import Polygon

from vector_rule_tool.deep_optimizer import (
    DeepOptimizerConfig,
    optimize_exact_edge_cover,
    qualifies_exact_cover,
)
from vector_rule_tool.engine import _LocalProjector, _apply_rule
from vector_rule_tool.models import RuleConfig


class DeepOptimizerTests(unittest.TestCase):
    def test_optimizer_never_worsens_or_breaks_a_feasible_cover(self) -> None:
        source = Polygon(
            [
                (0, 0),
                (20000, 0),
                (20000, 4000),
                (8000, 4000),
                (8000, 12000),
                (0, 12000),
            ]
        )
        baseline, _ = _apply_rule(
            source,
            CRS.from_epsg(3857),
            RuleConfig(5, 25),
            1,
        )
        self.assertIsInstance(baseline, Polygon)
        projector = _LocalProjector(CRS.from_epsg(3857), source)
        source_metric = projector.to_metric(source)
        baseline_metric = projector.to_metric(baseline)
        self.assertIsInstance(baseline_metric, Polygon)
        config = DeepOptimizerConfig(
            target_edge_m=5000.0,
            required_area_m2=25_001_000.0,
            flexible_passes=1,
            anneal_iterations=40,
            seed=12345,
        )

        result = optimize_exact_edge_cover(
            source_metric,
            baseline_metric,
            config,
        )

        self.assertLessEqual(
            result.final_area_m2,
            result.initial_area_m2 + 0.01,
        )
        self.assertTrue(
            qualifies_exact_cover(
                result.polygon,
                source_metric,
                config,
            )
        )
        self.assertGreaterEqual(
            len(result.polygon.exterior.coords) - 1,
            4,
        )

    def test_triangle_is_rejected_even_with_exact_edges(self) -> None:
        triangle = Polygon(
            [
                (0.0, 0.0),
                (5000.0, 0.0),
                (2500.0, 5000.0 * math.sqrt(3.0) / 2.0),
            ]
        )
        config = DeepOptimizerConfig(
            target_edge_m=5000.0,
            required_area_m2=0.0,
            minimum_vertices=4,
        )

        self.assertFalse(
            qualifies_exact_cover(triangle, triangle, config)
        )

    def test_pseudo_triangle_with_padding_vertices_is_rejected(self) -> None:
        pseudo_triangle = Polygon(
            [
                (0.0, 0.0),
                (5000.0, 0.0),
                (10000.0, 0.0),
                (5000.0, 5000.0),
            ]
        )
        config = DeepOptimizerConfig(
            target_edge_m=5000.0,
            required_area_m2=0.0,
            edge_tolerance_m=3000.0,
        )

        self.assertFalse(
            qualifies_exact_cover(
                pseudo_triangle,
                pseudo_triangle,
                config,
            )
        )


if __name__ == "__main__":
    unittest.main()
