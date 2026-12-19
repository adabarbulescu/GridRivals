"""Deterministic GridRivals environment."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .mapgen import GridMap
from .types import Action, Position, move


@dataclass(frozen=True, slots=True)
class StepResult:
    reward: float
    terminated: bool
    truncated: bool
    collision: bool
    picked_up: bool
    delivered: bool


@dataclass(frozen=True, slots=True)
class Snapshot:
    position: Position
    carrying: bool
    delivered: bool
    steps: int


class GridRivalsEnv:
    """A minimal Gym-like environment without a Gym dependency."""

    def __init__(self, grid_map: GridMap, max_steps: int | None = None) -> None:
        self.map = grid_map
        self.max_steps = max_steps or grid_map.width * grid_map.height * 2
        self.position = grid_map.start
        self.carrying = self.position == grid_map.pickup
        self.delivered = self.carrying and self.position == grid_map.dropoff
        self.steps = 0
        self.history: list[Snapshot] = []
        self._record()

    def _record(self) -> None:
        self.history.append(self.snapshot())

    def snapshot(self) -> Snapshot:
        return Snapshot(
            position=self.position,
            carrying=self.carrying,
            delivered=self.delivered,
            steps=self.steps,
        )

    def reset(self) -> dict[str, NDArray[np.float32]]:
        self.position = self.map.start
        self.carrying = self.position == self.map.pickup
        self.delivered = self.carrying and self.position == self.map.dropoff
        self.steps = 0
        self.history = []
        self._record()
        return self.observation()

    def step(self, action: Action | int) -> StepResult:
        if self.delivered:
            raise RuntimeError("cannot step a terminated environment; call reset()")
        if self.steps >= self.max_steps:
            raise RuntimeError("cannot step a truncated environment; call reset()")

        action = Action(action)
        candidate = move(self.position, action)
        collision = not self.map.is_open(candidate)
        if not collision:
            self.position = candidate

        self.steps += 1
        picked_up = False
        if not self.carrying and self.position == self.map.pickup:
            self.carrying = True
            picked_up = True

        delivered_now = self.carrying and self.position == self.map.dropoff
        if delivered_now:
            self.delivered = True

        reward = -0.01
        if collision:
            reward -= 0.09
        if picked_up:
            reward += 1.0
        if delivered_now:
            reward += 5.0

        truncated = self.steps >= self.max_steps and not self.delivered
        self._record()
        return StepResult(
            reward=reward,
            terminated=self.delivered,
            truncated=truncated,
            collision=collision,
            picked_up=picked_up,
            delivered=delivered_now,
        )

    def observation(self) -> dict[str, NDArray[np.float32]]:
        """Return five image-like channels and two scalar state features."""

        grid = np.zeros((5, self.map.height, self.map.width), dtype=np.float32)
        for y in range(self.map.height):
            for x in range(self.map.width):
                position = (x, y)
                if position in self.map.walls:
                    grid[0, y, x] = 1.0
                else:
                    grid[1, y, x] = 1.0

        grid[2, self.position[1], self.position[0]] = 1.0
        if not self.carrying:
            grid[3, self.map.pickup[1], self.map.pickup[0]] = 1.0
        grid[4, self.map.dropoff[1], self.map.dropoff[0]] = 1.0
        state = np.array(
            [float(self.carrying), self.steps / self.max_steps],
            dtype=np.float32,
        )
        return {"grid": grid, "state": state}

