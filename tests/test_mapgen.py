from __future__ import annotations

from collections import deque
import random
import unittest

from gridrivals.mapgen import GridMap, MapGenConfig, generate_map, map_stats


def _border_walls(width: int, height: int) -> set[tuple[int, int]]:
    return {
        (x, y)
        for y in range(height)
        for x in range(width)
        if x in {0, width - 1} or y in {0, height - 1}
    }


class MapGenerationTests(unittest.TestCase):
    def test_same_seed_reproduces_identical_map_and_stats(self) -> None:
        left = generate_map(seed=19)
        right = generate_map(seed=19)
        self.assertEqual(left, right)
        self.assertEqual(map_stats(left), map_stats(right))

    def test_different_seeds_change_map_or_mission(self) -> None:
        self.assertNotEqual(generate_map(seed=19), generate_map(seed=20))

    def test_generation_does_not_mutate_global_random_state(self) -> None:
        random.seed(12345)
        before = random.getstate()
        generate_map(seed=7)
        self.assertEqual(before, random.getstate())

    def test_special_positions_are_distinct_open_cells(self) -> None:
        for seed in range(100):
            grid_map = generate_map(seed=seed)
            points = {grid_map.start, grid_map.pickup, grid_map.dropoff}
            self.assertEqual(len(points), 3)
            self.assertTrue(all(grid_map.is_open(point) for point in points))

    def test_default_maps_are_cyclic_and_connected_over_500_seeds(self) -> None:
        open_counts: set[int] = set()
        config = MapGenConfig(width=15, height=15)
        min_sep = config.resolved_min_pair_distance
        for seed in range(500):
            grid_map = generate_map(seed=seed, config=config)
            seen = {grid_map.start}
            queue = deque([grid_map.start])
            while queue:
                current = queue.popleft()
                for _, neighbor in grid_map.neighbors(current):
                    if neighbor not in seen:
                        seen.add(neighbor)
                        queue.append(neighbor)
            self.assertEqual(seen, set(grid_map.floor))

            stats = map_stats(grid_map)
            self.assertGreaterEqual(stats.cycle_rank, 1)
            self.assertGreaterEqual(stats.start_pickup_distance, min_sep)
            self.assertGreaterEqual(stats.pickup_dropoff_distance, min_sep)
            self.assertGreaterEqual(stats.start_dropoff_distance, min_sep)
            self.assertEqual(
                stats.optimal_mission_length,
                stats.start_pickup_distance + stats.pickup_dropoff_distance,
            )
            open_counts.add(stats.open_cells)

        self.assertGreater(len(open_counts), 10)

    def test_unsatisfiable_min_pair_distance_raises(self) -> None:
        config = MapGenConfig(width=7, height=7, min_pair_distance=999)
        with self.assertRaises(ValueError):
            generate_map(seed=1, config=config)

    def test_border_is_closed(self) -> None:
        grid_map = generate_map(width=17, height=13, seed=4)
        for x in range(grid_map.width):
            self.assertIn((x, 0), grid_map.walls)
            self.assertIn((x, grid_map.height - 1), grid_map.walls)
        for y in range(grid_map.height):
            self.assertIn((0, y), grid_map.walls)
            self.assertIn((grid_map.width - 1, y), grid_map.walls)

    def test_even_or_small_dimensions_are_rejected(self) -> None:
        for width, height in ((6, 7), (7, 6), (8, 9), (9, 8)):
            with self.assertRaises(ValueError):
                generate_map(width=width, height=height)

    def test_invalid_config_values_are_rejected(self) -> None:
        for bad_kwargs in (
            {"braid_factor": -0.1},
            {"braid_factor": 1.1},
            {"openness": -0.01},
            {"openness": 1.5},
            {"min_pair_distance": 0},
            {"min_pair_distance": -2},
            {"min_pair_distance": True},
        ):
            with self.assertRaises(ValueError):
                MapGenConfig(**bad_kwargs)

    def test_gridmap_invariants_reject_invalid_maps(self) -> None:
        walls = frozenset(_border_walls(7, 7))
        # Even dimension
        with self.assertRaises(ValueError):
            GridMap(6, 7, frozenset(_border_walls(6, 7)), (1, 1), (2, 1), (3, 1), 0)
        # Open border
        open_border = set(walls)
        open_border.remove((0, 3))
        with self.assertRaises(ValueError):
            GridMap(7, 7, frozenset(open_border), (1, 1), (2, 1), (3, 1), 0)
        # Special position in wall
        with self.assertRaises(ValueError):
            GridMap(7, 7, walls, (0, 0), (2, 1), (3, 1), 0)
        # Special position out of bounds
        with self.assertRaises(ValueError):
            GridMap(7, 7, walls, (9, 1), (2, 1), (3, 1), 0)
        # Duplicate special positions
        with self.assertRaises(ValueError):
            GridMap(7, 7, walls, (1, 1), (1, 1), (3, 1), 0)
        # Disconnected floor
        split_walls = set(walls) | {(3, y) for y in range(7)}
        with self.assertRaises(ValueError):
            GridMap(7, 7, frozenset(split_walls), (1, 1), (2, 1), (5, 5), 0)


if __name__ == "__main__":
    unittest.main()
