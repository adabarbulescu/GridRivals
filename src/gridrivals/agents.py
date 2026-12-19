"""Reference agents used to validate the arena."""

from __future__ import annotations

from dataclasses import dataclass, field

from .env import GridRivalsEnv
from .pathfinding import solve_mission
from .types import Action


@dataclass(slots=True)
class AStarAgent:
    """An optimal teacher, never a tournament contestant."""

    _actions: list[Action] = field(default_factory=list)
    _index: int = 0

    def reset(self, env: GridRivalsEnv) -> None:
        self._actions = solve_mission(env.map)
        self._index = 0

    def act(self) -> Action:
        if self._index >= len(self._actions):
            raise RuntimeError("A* plan exhausted")
        action = self._actions[self._index]
        self._index += 1
        return action

    @property
    def plan_length(self) -> int:
        return len(self._actions)

