"""Teacher-demonstration dataset generation."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable

import numpy as np
from numpy.typing import NDArray

from .env import GridRivalsEnv
from .mapgen import generate_map
from .pathfinding import MissionState, optimal_actions, solve_mission
from .types import Action


@dataclass(frozen=True, slots=True)
class DatasetSummary:
    output: Path
    maps: int
    examples: int
    width: int
    height: int


def _action_mask(actions: Iterable[Action]) -> NDArray[np.uint8]:
    mask = np.zeros(len(Action), dtype=np.uint8)
    for action in actions:
        mask[int(action)] = 1
    return mask


def generate_demonstrations(
    seeds: Iterable[int],
    output: str | Path,
    width: int = 15,
    height: int = 15,
) -> DatasetSummary:
    """Generate compressed optimal demonstrations for a sequence of map seeds."""

    seed_list = list(seeds)
    if not seed_list:
        raise ValueError("at least one map seed is required")

    grids: list[NDArray[np.uint8]] = []
    states: list[NDArray[np.float32]] = []
    labels: list[NDArray[np.uint8]] = []
    map_seeds: list[int] = []
    steps: list[int] = []

    for seed in seed_list:
        grid_map = generate_map(width=width, height=height, seed=seed)
        env = GridRivalsEnv(grid_map)
        plan = solve_mission(grid_map)

        for step_index, teacher_action in enumerate(plan):
            observation = env.observation()
            state = MissionState(env.position, env.carrying)
            valid_actions = optimal_actions(grid_map, state)
            if teacher_action not in valid_actions:
                raise RuntimeError("A* teacher action is absent from optimal labels")
            grids.append(observation["grid"].astype(np.uint8, copy=False))
            states.append(observation["state"])
            labels.append(_action_mask(valid_actions))
            map_seeds.append(seed)
            steps.append(step_index)
            result = env.step(teacher_action)
            if result.truncated:
                raise RuntimeError("optimal teacher exceeded environment step budget")

        if not env.delivered:
            raise RuntimeError("teacher demonstration did not finish the mission")

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        grids=np.stack(grids),
        states=np.stack(states),
        labels=np.stack(labels),
        map_seeds=np.asarray(map_seeds, dtype=np.int64),
        steps=np.asarray(steps, dtype=np.int32),
    )
    metadata = {
        "format_version": 1,
        "maps": len(seed_list),
        "examples": len(grids),
        "width": width,
        "height": height,
        "channels": ["walls", "floor", "agent", "pickup", "dropoff"],
        "actions": {action.name: int(action) for action in Action},
        "label_type": "multi_hot_optimal_actions",
        "seeds": seed_list,
    }
    output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return DatasetSummary(
        output=output,
        maps=len(seed_list),
        examples=len(grids),
        width=width,
        height=height,
    )

