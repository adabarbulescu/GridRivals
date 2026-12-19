"""Deterministic GridRivals environment."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .mapgen import GridMap
from .observation import encode_observation
from .types import Action, Position, move


@dataclass(frozen=True, slots=True)
class StepResult:
    reward: float
    terminated: bool
    truncated: bool
    collision: bool
    picked_up: bool
    delivered: bool
    invalid_action: bool = False


@dataclass(frozen=True, slots=True)
class Snapshot:
    position: Position
    carrying: bool
    delivered: bool
    steps: int


def _coerce_action(action: object) -> Action | None:
    """Return a valid ``Action`` or ``None`` for invalid actions.

    Rejects booleans explicitly because ``isinstance(True, int)`` is ``True`` in Python.
    """

    if isinstance(action, Action):
        return action
    if isinstance(action, bool):
        return None
    if isinstance(action, (int, np.integer)):
        try:
            return Action(int(action))
        except ValueError:
            return None
    return None


class GridRivalsEnv:
    """A minimal, headless Gym-like environment without a Gym dependency.

    Terminal vs. truncated semantics:
        - ``terminated=True`` when the agent reaches ``dropoff`` while carrying the parcel.
        - ``truncated=True`` when ``steps == max_steps`` without completing delivery.
        - Stepping a terminated or truncated environment raises ``RuntimeError`` until
          ``reset()`` is called.
    """

    def __init__(self, grid_map: GridMap, max_steps: int | None = None) -> None:
        self.map = grid_map
        if max_steps is None:
            resolved_max = grid_map.width * grid_map.height * 2
        else:
            if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps <= 0:
                raise ValueError("max_steps must be a positive integer")
            resolved_max = max_steps
        self.max_steps = resolved_max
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

    def reset(self) -> NDArray[np.float32]:
        self.position = self.map.start
        self.carrying = self.position == self.map.pickup
        self.delivered = self.carrying and self.position == self.map.dropoff
        self.steps = 0
        self.history = []
        self._record()
        return self.observation()

    def step(self, action: Action | int | object) -> StepResult:
        if self.delivered:
            raise RuntimeError("cannot step a terminated environment; call reset()")
        if self.steps >= self.max_steps:
            raise RuntimeError("cannot step a truncated environment; call reset()")

        parsed = _coerce_action(action)
        invalid_action = parsed is None
        if parsed is None:
            collision = True
        else:
            candidate = move(self.position, parsed)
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
            invalid_action=invalid_action,
        )

    def observation(self) -> NDArray[np.float32]:
        """Return the canonical v2 ``(5, height, width)`` float32 observation."""

        return encode_observation(self.map, self.position, self.carrying)
