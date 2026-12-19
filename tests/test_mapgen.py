from __future__ import annotations

from collections import deque
import random
import unittest

from gridrivals.mapgen import generate_map


class MapGenerationTests(unittest.TestCase):
    def test_same_seed_reproduces_identical_map(self) -> None:
        self.assertEqual(generate_map(seed=19), generate_map(seed=19))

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

    def test_every_floor_cell_is_connected(self) -> None:
        for seed in range(30):
            grid_map = generate_map(width=17, height=13, seed=seed)
            seen = {grid_map.start}
            queue = deque([grid_map.start])
            while queue:
                current = queue.popleft()
                for _, neighbor in grid_map.neighbors(current):
                    if neighbor not in seen:
                        seen.add(neighbor)
                        queue.append(neighbor)
            self.assertEqual(seen, set(grid_map.floor))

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


if __name__ == "__main__":
    unittest.main()

