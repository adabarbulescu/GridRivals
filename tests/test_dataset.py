from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from gridrivals.dataset import generate_demonstrations


class DatasetTests(unittest.TestCase):
    def test_generator_writes_reproducible_arrays_and_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            left = Path(directory) / "left.npz"
            right = Path(directory) / "right.npz"
            left_summary = generate_demonstrations(range(3), left, width=9, height=9)
            right_summary = generate_demonstrations(range(3), right, width=9, height=9)

            self.assertEqual(left_summary.examples, right_summary.examples)
            with np.load(left) as left_data, np.load(right) as right_data:
                self.assertEqual(left_data["grids"].shape[1:], (5, 9, 9))
                self.assertEqual(left_data["states"].shape[1:], (2,))
                self.assertEqual(left_data["labels"].shape[1:], (4,))
                self.assertEqual(left_data["grids"].dtype, np.uint8)
                self.assertEqual(left_data["labels"].dtype, np.uint8)
                self.assertTrue(np.all(left_data["labels"].sum(axis=1) >= 1))
                for key in left_data.files:
                    np.testing.assert_array_equal(left_data[key], right_data[key])

            metadata = json.loads(left.with_suffix(".json").read_text())
            self.assertEqual(metadata["format_version"], 1)
            self.assertEqual(metadata["maps"], 3)
            self.assertEqual(metadata["examples"], left_summary.examples)
            self.assertEqual(metadata["label_type"], "multi_hot_optimal_actions")

    def test_empty_seed_range_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                generate_demonstrations([], Path(directory) / "empty.npz")


if __name__ == "__main__":
    unittest.main()

