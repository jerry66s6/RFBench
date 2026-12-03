from __future__ import annotations

from collections import Counter
import unittest

import numpy as np

from nl_rf_agent.geometry.pixel_grid import geometry_to_tokens, tokens_to_geometry
from nl_rf_agent.geometry.primitive_generators import balanced_distribution_targets, generate_valid_geometries
from nl_rf_agent.geometry.topology_checks import evaluate_topology, has_feed_launch_contact, has_left_right_path


class GeometryTests(unittest.TestCase):
    def test_token_round_trip(self) -> None:
        image = np.eye(4, dtype=np.uint8)
        tokens = geometry_to_tokens(image)
        parsed = tokens_to_geometry(tokens)
        np.testing.assert_array_equal(parsed, image)

    def test_left_right_path(self) -> None:
        image = np.zeros((4, 4), dtype=np.uint8)
        image[2, :] = 1
        self.assertTrue(has_left_right_path(image))
        self.assertTrue(evaluate_topology(image, allow_corner_only_contacts=True).valid)
        self.assertFalse(has_left_right_path(image, contact_rows=[1]))
        self.assertTrue(has_left_right_path(image, contact_rows=[2]))

    def test_feed_launch_contact_requires_both_edges(self) -> None:
        image = np.zeros((4, 4), dtype=np.uint8)
        image[1, 0] = 1
        image[1, -1] = 1
        image[2, 0] = 1
        self.assertFalse(has_feed_launch_contact(image, [1, 2]))
        self.assertTrue(has_feed_launch_contact(image, [1, 2], require_all_rows=False))

        report = evaluate_topology(
            image,
            allow_isolated_metal=True,
            require_left_right_path=False,
            feed_contact_rows=[1, 2],
            require_feed_launch_contact=True,
        )
        self.assertFalse(report.valid)
        self.assertIn("missing_feed_launch_contact", report.reasons)

    def test_generator_produces_valid_designs(self) -> None:
        designs = generate_valid_geometries(
            count=3,
            grid_n=16,
            seed=3,
            distributions=["edge_connected_random", "microstrip_primitives"],
            topology_kwargs={
                "fill_ratio_min": 0.05,
                "fill_ratio_max": 0.85,
                "require_left_right_path": True,
                "feed_contact_rows": [7, 8],
                "require_feed_launch_contact": True,
                "allow_isolated_metal": False,
                "allow_corner_only_contacts": False,
                "min_metal_run_px": 1,
            },
            force_feed_launch_contact=True,
        )
        self.assertEqual(len(designs), 3)
        self.assertTrue(all(d.topology["valid"] for d in designs))
        for design in designs:
            self.assertTrue(bool(design.image[7, 0] and design.image[7, -1]))
            self.assertTrue(bool(design.image[8, 0] and design.image[8, -1]))

    def test_balanced_distribution_targets(self) -> None:
        self.assertEqual(
            balanced_distribution_targets(7, ["a", "b", "c"]),
            {"a": 3, "b": 2, "c": 2},
        )

    def test_generator_can_balance_accepted_distributions(self) -> None:
        designs = generate_valid_geometries(
            count=6,
            grid_n=16,
            seed=4,
            distributions=["edge_connected_random", "microstrip_primitives"],
            topology_kwargs={
                "fill_ratio_min": 0.05,
                "fill_ratio_max": 0.85,
                "require_left_right_path": True,
                "feed_contact_rows": [7, 8],
                "require_feed_launch_contact": True,
                "allow_isolated_metal": False,
                "allow_corner_only_contacts": False,
                "min_metal_run_px": 1,
            },
            force_feed_launch_contact=True,
            balance_distributions=True,
        )
        counts = Counter(design.distribution for design in designs)
        self.assertEqual(counts["edge_connected_random"], 3)
        self.assertEqual(counts["microstrip_primitives"], 3)


if __name__ == "__main__":
    unittest.main()
