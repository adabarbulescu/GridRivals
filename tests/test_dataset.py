from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from gridrivals.dataset import (
    FORMAT_VERSION,
    generate_demonstrations,
    load_dataset,
    validate_disjoint_seeds,
    validate_seeds,
)
from gridrivals.mapgen import MapGenConfig, generate_map
from gridrivals.observation import OBSERVATION_CHANNELS, OBSERVATION_VERSION
from gridrivals.pathfinding import MissionState, optimal_actions
from gridrivals.types import Action


class DatasetTests(unittest.TestCase):
    def test_all_states_dataset_is_reproducible_with_checksums_and_multi_hot_labels(
        self,
    ) -> None:
        config = MapGenConfig(width=9, height=9, braid_factor=0.6, openness=0.25)
        seeds = range(5)
        with tempfile.TemporaryDirectory() as directory:
            left = Path(directory) / "left.npz"
            right = Path(directory) / "right.npz"
            left_summary = generate_demonstrations(
                seeds, left, split="train", map_config=config
            )
            right_summary = generate_demonstrations(
                seeds, right, split="train", map_config=config
            )

            self.assertEqual(left_summary.examples, right_summary.examples)
            self.assertEqual(left_summary.manifest_sha256, right_summary.manifest_sha256)
            self.assertEqual(left_summary.dataset_sha256, right_summary.dataset_sha256)
            self.assertEqual(left.read_bytes(), right.read_bytes())
            self.assertGreater(left_summary.multi_optimal_examples, 0)

            loaded = load_dataset(left)
            self.assertEqual(loaded.grids.shape[1:], (5, 9, 9))
            self.assertEqual(loaded.labels.shape[1:], (4,))
            self.assertEqual(loaded.grids.dtype, np.float32)
            self.assertEqual(loaded.labels.dtype, np.float32)
            self.assertTrue(np.all(loaded.labels.sum(axis=1) >= 1.0))
            self.assertGreater(int((loaded.labels.sum(axis=1) > 1.0).sum()), 0)

            # Verify every single generated example label (including recovery states)
            # matches exact optimal_actions() from the pathfinding teacher.
            expected_count = 0
            for idx, seed in enumerate(seeds):
                gm = generate_map(seed=seed, config=config)
                expected_count += 2 * (len(gm.floor) - 1)
            self.assertEqual(loaded.grids.shape[0], expected_count)

            for i in range(loaded.grids.shape[0]):
                grid = loaded.grids[i]
                seed = int(loaded.map_seeds[i])
                gm = generate_map(seed=seed, config=config)
                ay, ax = np.argwhere(grid[1] == 1.0)[0]
                carrying = bool(grid[4, 0, 0] == 1.0)
                expected_actions = optimal_actions(gm, MissionState((int(ax), int(ay)), carrying))
                actual_actions = {
                    Action(a) for a in range(len(Action)) if loaded.labels[i, a] == 1.0
                }
                self.assertEqual(actual_actions, expected_actions)

            metadata = json.loads(left.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["format_version"], FORMAT_VERSION)
            self.assertEqual(metadata["observation_version"], OBSERVATION_VERSION)
            self.assertEqual(metadata["channels"], list(OBSERVATION_CHANNELS))
            self.assertEqual(metadata["split"], "train")
            self.assertEqual(metadata["coverage"], "all_valid_non_terminal_states")
            self.assertEqual(metadata["dataset_sha256"], left_summary.dataset_sha256)
            self.assertEqual(metadata["manifest_sha256"], left_summary.manifest_sha256)

    def test_empty_and_duplicate_seeds_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            validate_seeds([])
        with self.assertRaises(ValueError):
            validate_seeds([0, 1, 0])
        with self.assertRaises(ValueError):
            validate_seeds([True, 1])

        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                generate_demonstrations([2, 2], Path(directory) / "dup.npz")

    def test_train_validation_seed_overlap_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            validate_disjoint_seeds([0, 1, 2], [2, 3, 4], left_name="train", right_name="val")

        with tempfile.TemporaryDirectory() as directory:
            train_path = Path(directory) / "train.npz"
            val_path = Path(directory) / "val.npz"
            config = MapGenConfig(width=9, height=9)
            generate_demonstrations(range(0, 3), train_path, split="train", map_config=config)
            with self.assertRaises(ValueError):
                generate_demonstrations(
                    range(2, 5),
                    val_path,
                    split="validation",
                    map_config=config,
                    reject_overlap_with=[train_path.with_suffix(".json")],
                )

    def test_load_dataset_detects_corrupted_checksum(self) -> None:
        config = MapGenConfig(width=9, height=9)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.npz"
            generate_demonstrations([0], path, split="train", map_config=config)
            path.write_bytes(path.read_bytes() + b"\x00")
            with self.assertRaises(ValueError):
                load_dataset(path)


if __name__ == "__main__":
    unittest.main()
