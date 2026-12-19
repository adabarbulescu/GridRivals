from __future__ import annotations

from collections import deque
import tempfile
from pathlib import Path
import unittest

import numpy as np

from gridrivals.env import GridRivalsEnv
from gridrivals.mapgen import GridMap, generate_map
from gridrivals.pathfinding import MissionState, solve_mission
from gridrivals.pathfinding import optimal_actions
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

    def test_collision_consumes_step_without_moving(self) -> None:
        env = GridRivalsEnv(open_room_map())
        result = env.step(Action.UP)
        self.assertTrue(result.collision)
        self.assertEqual(env.position, (1, 1))
        self.assertEqual(env.steps, 1)
        self.assertAlmostEqual(result.reward, -0.10)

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

    def test_observation_contract_and_state_updates(self) -> None:
        grid_map = generate_map(seed=8)
        env = GridRivalsEnv(grid_map)
        before = env.observation()
        self.assertEqual(before["grid"].shape, (5, 15, 15))
        self.assertEqual(before["state"].shape, (2,))
        self.assertEqual(before["grid"].dtype, np.float32)
        self.assertEqual(float(before["grid"][2].sum()), 1.0)
        self.assertEqual(float(before["grid"][3].sum()), 1.0)
        self.assertEqual(float(before["grid"][4].sum()), 1.0)
        np.testing.assert_array_equal(
            before["grid"][0] + before["grid"][1],
            np.ones((15, 15), dtype=np.float32),
        )

        env.step(solve_mission(grid_map)[0])
        after = env.observation()
        self.assertFalse(np.array_equal(before["grid"][2], after["grid"][2]))
        before["grid"].fill(99)
        self.assertLess(float(env.observation()["grid"].max()), 2.0)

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

    def test_replay_renderer_writes_a_nonempty_gif(self) -> None:
        grid_map = generate_map(width=9, height=9, seed=2)
        env = GridRivalsEnv(grid_map)
        for action in solve_mission(grid_map):
            env.step(action)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "replay.gif"
            save_replay(grid_map, env.history, output, cell_size=8, frame_ms=10)
            self.assertGreater(output.stat().st_size, 100)
            self.assertEqual(output.read_bytes()[:6], b"GIF89a")


if __name__ == "__main__":
    unittest.main()

