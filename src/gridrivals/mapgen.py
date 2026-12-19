"""Procedural warehouse generation with connectivity guarantees."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import random

from .types import Action, Position, move


@dataclass(frozen=True, slots=True)
class GridMap:
    """Immutable warehouse definition using ``(x, y)`` coordinates."""

    width: int
    height: int
    walls: frozenset[Position]
    start: Position
    pickup: Position
    dropoff: Position
    seed: int

    def in_bounds(self, position: Position) -> bool:
        x, y = position
        return 0 <= x < self.width and 0 <= y < self.height

    def is_open(self, position: Position) -> bool:
        return self.in_bounds(position) and position not in self.walls

    @property
    def floor(self) -> frozenset[Position]:
        return frozenset(
            (x, y)
            for y in range(self.height)
            for x in range(self.width)
            if (x, y) not in self.walls
        )

    def neighbors(self, position: Position) -> list[tuple[Action, Position]]:
        result: list[tuple[Action, Position]] = []
        for action in Action:
            candidate = move(position, action)
            if self.is_open(candidate):
                result.append((action, candidate))
        return result

    def to_ascii(self, agent: Position | None = None, carrying: bool = False) -> str:
        rows: list[str] = []
        for y in range(self.height):
            row: list[str] = []
            for x in range(self.width):
                position = (x, y)
                if position == agent:
                    row.append("&" if carrying else "@")
                elif position in self.walls:
                    row.append("#")
                elif position == self.start:
                    row.append("S")
                elif position == self.pickup:
                    row.append("P")
                elif position == self.dropoff:
                    row.append("D")
                else:
                    row.append(".")
            rows.append("".join(row))
        return "\n".join(rows)


def _validate_size(width: int, height: int) -> None:
    if width < 7 or height < 7:
        raise ValueError("width and height must be at least 7")
    if width % 2 == 0 or height % 2 == 0:
        raise ValueError("width and height must be odd")


def _distances(grid_map: GridMap, origin: Position) -> dict[Position, int]:
    distances = {origin: 0}
    queue: deque[Position] = deque([origin])
    while queue:
        current = queue.popleft()
        for _, neighbor in grid_map.neighbors(current):
            if neighbor not in distances:
                distances[neighbor] = distances[current] + 1
                queue.append(neighbor)
    return distances


def _farthest(
    grid_map: GridMap,
    origin: Position,
    excluded: set[Position],
    rng: random.Random,
) -> Position:
    distances = _distances(grid_map, origin)
    eligible = [position for position in distances if position not in excluded]
    max_distance = max(distances[position] for position in eligible)
    candidates = sorted(
        position for position in eligible if distances[position] == max_distance
    )
    return rng.choice(candidates)


def generate_map(width: int = 15, height: int = 15, seed: int = 0) -> GridMap:
    """Generate a perfect maze and place a separated mission on it."""

    _validate_size(width, height)
    rng = random.Random(seed)
    walls: set[Position] = {
        (x, y) for y in range(height) for x in range(width)
    }

    first_cell = (rng.randrange(1, width, 2), rng.randrange(1, height, 2))
    walls.remove(first_cell)
    stack = [first_cell]
    visited = {first_cell}
    carve_steps = [(0, -2), (2, 0), (0, 2), (-2, 0)]

    while stack:
        current = stack[-1]
        candidates: list[Position] = []
        for dx, dy in carve_steps:
            candidate = current[0] + dx, current[1] + dy
            if (
                1 <= candidate[0] < width - 1
                and 1 <= candidate[1] < height - 1
                and candidate not in visited
            ):
                candidates.append(candidate)

        if not candidates:
            stack.pop()
            continue

        nxt = rng.choice(candidates)
        between = ((current[0] + nxt[0]) // 2, (current[1] + nxt[1]) // 2)
        walls.discard(between)
        walls.discard(nxt)
        visited.add(nxt)
        stack.append(nxt)

    provisional = GridMap(
        width=width,
        height=height,
        walls=frozenset(walls),
        start=first_cell,
        pickup=first_cell,
        dropoff=first_cell,
        seed=seed,
    )

    anchor = rng.choice(sorted(provisional.floor))
    start = _farthest(provisional, anchor, set(), rng)
    pickup = _farthest(provisional, start, {start}, rng)
    dropoff = _farthest(provisional, pickup, {start, pickup}, rng)

    return GridMap(
        width=width,
        height=height,
        walls=frozenset(walls),
        start=start,
        pickup=pickup,
        dropoff=dropoff,
        seed=seed,
    )

