from __future__ import annotations

from collections import deque
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from gridrivals.env import GridRivalsEnv
from gridrivals.mapgen import GridMap, generate_map
from gridrivals.observation import NUM_CHANNELS, OBSERVATION_VERSION, encode_observation
from gridrivals.pathfinding import MissionState, optimal_actions, solve_mission
from gridrivals.render import save_replay
from gridrivals.types import Action


def open_room_map() -> GridMap:
    return GridMap(
        width=7,
        height=7,
        walls=frozenset(
            (x, y)
            for y in range(7)
            for x in range(7)
            if x in {0, 6} or y in {0, 6}
        ),
        start=(1, 1),
        pickup=(2, 1),
        dropoff=(3, 1),
        seed=0,
    )


def cyclic_tie_map() -> GridMap:
    return GridMap(
        width=7,
        height=7,
        walls=frozenset(
            (x, y)
            for y in range(7)
            for x in range(7)
            if x in {0, 6} or y in {0, 6}
        ),
        start=(1, 1),
        pickup=(3, 3),
        dropoff=(5, 5),
        seed=0,
    )


def bfs_optimal_length(grid_map: GridMap) -> int:
    start = MissionState(grid_map.start, grid_map.start == grid_map.pickup)
    queue = deque([(start, 0)])
    seen = {start}
    while queue:
        state, distance = queue.popleft()
        if state.carrying and state.position == grid_map.dropoff:
            return distance
        for _, neighbor in grid_map.neighbors(state.position):
            nxt = MissionState(
                neighbor,
                state.carrying or neighbor == grid_map.pickup,
            )
            if nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, distance + 1))
    raise AssertionError("mission should be reachable")


class EnvironmentTests(unittest.TestCase):
    def test_astar_delivers_optimally_on_many_maps(self) -> None:
        for seed in range(100):
            grid_map = generate_map(seed=seed)
            actions = solve_mission(grid_map)
            self.assertEqual(len(actions), bfs_optimal_length(grid_map))
            env = GridRivalsEnv(grid_map)
            pickup_events = 0
            for action in actions:
                result = env.step(action)
                pickup_events += int(result.picked_up)
            self.assertTrue(env.delivered)
            self.assertEqual(env.position, grid_map.dropoff)
            self.assertEqual(pickup_events, 1)
            self.assertEqual(len(env.history), len(actions) + 1)

    def test_astar_action_is_always_in_optimal_action_set(self) -> None:
        for seed in range(25):
            grid_map = generate_map(seed=seed)
            env = GridRivalsEnv(grid_map)
            for action in solve_mission(grid_map):
                choices = optimal_actions(
                    grid_map,
                    MissionState(env.position, env.carrying),
                )
                self.assertIn(action, choices)
                env.step(action)

    def test_cyclic_map_has_multiple_optimal_actions(self) -> None:
        grid_map = cyclic_tie_map()
        pre_choices = optimal_actions(grid_map, MissionState((1, 1), False))
        self.assertEqual(pre_choices, frozenset({Action.RIGHT, Action.DOWN}))
        post_choices = optimal_actions(grid_map, MissionState((3, 3), True))
        self.assertEqual(post_choices, frozenset({Action.RIGHT, Action.DOWN}))

    def test_collision_consumes_step_without_moving(self) -> None:
        env = GridRivalsEnv(open_room_map())
        result = env.step(Action.UP)
        self.assertTrue(result.collision)
        self.assertFalse(result.invalid_action)
        self.assertEqual(env.position, (1, 1))
        self.assertEqual(env.steps, 1)
        self.assertAlmostEqual(result.reward, -0.10)

    def test_invalid_integer_and_non_integer_actions_count_as_collisions(self) -> None:
        for bad_action in (-1, 4, 99, True, False, "RIGHT", None, 1.5):
            env = GridRivalsEnv(open_room_map())
            result = env.step(bad_action)
            self.assertTrue(result.collision)
            self.assertTrue(result.invalid_action)
            self.assertEqual(env.position, (1, 1))
            self.assertEqual(env.steps, 1)
            self.assertAlmostEqual(result.reward, -0.10)

    def test_max_steps_validation_rejects_zero_and_negative(self) -> None:
        grid_map = open_room_map()
        for bad_max in (0, -1, -100, True, False, 1.5):
            with self.assertRaises(ValueError):
                GridRivalsEnv(grid_map, max_steps=bad_max)

    def test_dropoff_before_pickup_does_not_finish(self) -> None:
        env = GridRivalsEnv(open_room_map())
        env.step(Action.DOWN)
        env.step(Action.RIGHT)
        env.step(Action.RIGHT)
        env.step(Action.UP)
        self.assertEqual(env.position, env.map.dropoff)
        self.assertFalse(env.carrying)
        self.assertFalse(env.delivered)

    def test_pickup_and_delivery_fire_once(self) -> None:
        env = GridRivalsEnv(open_room_map())
        pickup = env.step(Action.RIGHT)
        delivery = env.step(Action.RIGHT)
        self.assertTrue(pickup.picked_up)
        self.assertFalse(pickup.delivered)
        self.assertTrue(delivery.delivered)
        self.assertTrue(delivery.terminated)
        with self.assertRaises(RuntimeError):
            env.step(Action.LEFT)

    def test_truncation_is_distinct_from_termination(self) -> None:
        env = GridRivalsEnv(open_room_map(), max_steps=1)
        result = env.step(Action.DOWN)
        self.assertTrue(result.truncated)
        self.assertFalse(result.terminated)
        self.assertFalse(env.delivered)
        with self.assertRaises(RuntimeError):
            env.step(Action.UP)

    def test_observation_v2_before_and_after_pickup(self) -> None:
        self.assertEqual(OBSERVATION_VERSION, 2)
        self.assertEqual(NUM_CHANNELS, 5)
        grid_map = open_room_map()
        env = GridRivalsEnv(grid_map)

        before = env.observation()
        self.assertIsInstance(before, np.ndarray)
        self.assertEqual(before.shape, (5, 7, 7))
        self.assertEqual(before.dtype, np.float32)
        self.assertEqual(float(before[1].sum()), 1.0)
        self.assertEqual(before[1, 1, 1], 1.0)
        self.assertEqual(float(before[2].sum()), 1.0)
        self.assertEqual(before[2, 1, 2], 1.0)
        self.assertEqual(float(before[3].sum()), 1.0)
        self.assertEqual(before[3, 1, 3], 1.0)
        np.testing.assert_array_equal(before[4], np.zeros((7, 7), dtype=np.float32))
        np.testing.assert_array_equal(
            before, encode_observation(grid_map, (1, 1), carrying=False)
        )

        # Pick up parcel.
        result = env.step(Action.RIGHT)
        self.assertTrue(result.picked_up)
        after = env.observation()
        self.assertEqual(after.shape, (5, 7, 7))
        self.assertEqual(after.dtype, np.float32)
        self.assertEqual(after[1, 1, 2], 1.0)
        np.testing.assert_array_equal(after[2], np.zeros((7, 7), dtype=np.float32))
        self.assertEqual(after[3, 1, 3], 1.0)
        np.testing.assert_array_equal(after[4], np.ones((7, 7), dtype=np.float32))
        np.testing.assert_array_equal(
            after, encode_observation(grid_map, (2, 1), carrying=True)
        )

        # Returned arrays are independent copies.
        before.fill(99.0)
        self.assertLess(float(env.observation().max()), 2.0)

    def test_same_map_and_actions_produce_same_replay(self) -> None:
        grid_map = generate_map(seed=12)
        actions = solve_mission(grid_map)
        left = GridRivalsEnv(grid_map)
        right = GridRivalsEnv(grid_map)
        for action in actions:
            self.assertEqual(left.step(action), right.step(action))
        self.assertEqual(left.history, right.history)

    def test_reset_restores_initial_state_and_history(self) -> None:
        grid_map = generate_map(seed=3)
        env = GridRivalsEnv(grid_map)
        env.step(solve_mission(grid_map)[0])
        env.reset()
        self.assertEqual(env.position, grid_map.start)
        self.assertFalse(env.carrying)
        self.assertFalse(env.delivered)
        self.assertEqual(env.steps, 0)
        self.assertEqual(len(env.history), 1)

    def test_replay_renderer_writes_deterministic_gif_bytes(self) -> None:
        grid_map = generate_map(width=9, height=9, seed=2)
        env = GridRivalsEnv(grid_map)
        for action in solve_mission(grid_map):
            env.step(action)
        with tempfile.TemporaryDirectory() as directory:
            left = Path(directory) / "left.gif"
            right = Path(directory) / "right.gif"
            save_replay(grid_map, env.history, left, cell_size=8, frame_ms=10)
            save_replay(grid_map, env.history, right, cell_size=8, frame_ms=10)
            left_bytes = left.read_bytes()
            self.assertGreater(len(left_bytes), 100)
            self.assertEqual(left_bytes[:6], b"GIF89a")
            self.assertEqual(left_bytes, right.read_bytes())

    def test_package_imports_without_optional_dependencies(self) -> None:
        code = (
            "import sys\n"
            "sys.modules['PIL'] = None\n"
            "sys.modules['torch'] = None\n"
            "import gridrivals\n"
            "from gridrivals import GridRivalsEnv, generate_map, encode_observation\n"
            "m = generate_map(width=9, height=9, seed=0)\n"
            "e = GridRivalsEnv(m)\n"
            "obs = e.observation()\n"
            "assert obs.shape == (5, 9, 9)\n"
        )
        completed = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, msg=completed.stderr)


if __name__ == "__main__":
    unittest.main()
