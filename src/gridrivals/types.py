"""Shared domain types."""

from __future__ import annotations

from enum import IntEnum

Position = tuple[int, int]


class Action(IntEnum):
    """The four legal moves produced by every agent."""

    UP = 0
    RIGHT = 1
    DOWN = 2
    LEFT = 3

    @property
    def delta(self) -> Position:
        return {
            Action.UP: (0, -1),
            Action.RIGHT: (1, 0),
            Action.DOWN: (0, 1),
            Action.LEFT: (-1, 0),
        }[self]


def move(position: Position, action: Action) -> Position:
    """Apply an action to a position without checking map boundaries."""

    dx, dy = action.delta
    return position[0] + dx, position[1] + dy

