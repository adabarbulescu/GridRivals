"""Optimal teacher policy for pickup-and-delivery missions."""

from __future__ import annotations

from dataclasses import dataclass
from collections import deque
import heapq
import itertools

from .mapgen import GridMap
from .types import Action, Position


@dataclass(frozen=True, slots=True)
class MissionState:
    position: Position
    carrying: bool


def _manhattan(left: Position, right: Position) -> int:
    return abs(left[0] - right[0]) + abs(left[1] - right[1])


def _heuristic(grid_map: GridMap, state: MissionState) -> int:
    if state.carrying:
        return _manhattan(state.position, grid_map.dropoff)
    return _manhattan(state.position, grid_map.pickup) + _manhattan(
        grid_map.pickup, grid_map.dropoff
    )


def distance_map(grid_map: GridMap, target: Position) -> dict[Position, int]:
    """Return exact shortest-path distances from every open cell to target."""

    if not grid_map.is_open(target):
        raise ValueError("distance target must be an open cell")
    distances = {target: 0}
    queue: deque[Position] = deque([target])
    while queue:
        current = queue.popleft()
        for _, neighbor in grid_map.neighbors(current):
            if neighbor not in distances:
                distances[neighbor] = distances[current] + 1
                queue.append(neighbor)
    return distances


def optimal_actions(grid_map: GridMap, state: MissionState) -> frozenset[Action]:
    """Return every action that keeps the mission on a shortest path."""

    target = grid_map.dropoff if state.carrying else grid_map.pickup
    distances = distance_map(grid_map, target)
    current_distance = distances[state.position]
    if current_distance == 0:
        if not state.carrying:
            state = MissionState(state.position, True)
            return optimal_actions(grid_map, state)
        return frozenset()

    return frozenset(
        action
        for action, neighbor in grid_map.neighbors(state.position)
        if distances[neighbor] == current_distance - 1
    )


def solve_mission(grid_map: GridMap) -> list[Action]:
    """Return an optimal action sequence for the complete mission."""

    start = MissionState(
        position=grid_map.start,
        carrying=grid_map.start == grid_map.pickup,
    )
    counter = itertools.count()
    frontier: list[tuple[int, int, int, MissionState]] = [
        (_heuristic(grid_map, start), 0, next(counter), start)
    ]
    best_cost = {start: 0}
    parent: dict[MissionState, tuple[MissionState, Action]] = {}

    while frontier:
        _, cost, _, current = heapq.heappop(frontier)
        if cost != best_cost.get(current):
            continue
        if current.carrying and current.position == grid_map.dropoff:
            actions: list[Action] = []
            cursor = current
            while cursor != start:
                previous, action = parent[cursor]
                actions.append(action)
                cursor = previous
            actions.reverse()
            return actions

        for action, neighbor in grid_map.neighbors(current.position):
            nxt = MissionState(
                position=neighbor,
                carrying=current.carrying or neighbor == grid_map.pickup,
            )
            candidate_cost = cost + 1
            if candidate_cost >= best_cost.get(nxt, 10**12):
                continue
            best_cost[nxt] = candidate_cost
            parent[nxt] = (current, action)
            heapq.heappush(
                frontier,
                (
                    candidate_cost + _heuristic(grid_map, nxt),
                    candidate_cost,
                    next(counter),
                    nxt,
                ),
            )

    raise RuntimeError("generated map has no solvable pickup-and-delivery mission")

