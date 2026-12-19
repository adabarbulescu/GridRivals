"""Procedural warehouse generation with connectivity, cycle, and separation guarantees."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
import random

from .types import Action, Position, move


@dataclass(frozen=True, slots=True)
class MapGenConfig:
    """Configuration for deterministic procedural map generation.

    Attributes:
        width: Odd grid width (at least 7).
        height: Odd grid height (at least 7).
        braid_factor: Probability in [0, 1] of opening a wall at each maze dead end
            to create cycles and alternate routes.
        openness: Upper bound fraction in [0, 1] of remaining interior walls opened
            with per-map variation to diversify open-cell counts and junctions.
        min_pair_distance: Minimum graph shortest-path distance required between
            every pair among (start, pickup, dropoff). Defaults to
            ``max(2, min(width, height) // 3)``.
    """

    width: int = 15
    height: int = 15
    braid_factor: float = 0.45
    openness: float = 0.20
    min_pair_distance: int | None = None

    def __post_init__(self) -> None:
        _validate_size(self.width, self.height)
        if not (0.0 <= self.braid_factor <= 1.0):
            raise ValueError("braid_factor must be between 0.0 and 1.0")
        if not (0.0 <= self.openness <= 1.0):
            raise ValueError("openness must be between 0.0 and 1.0")
        if self.min_pair_distance is not None:
            if (
                isinstance(self.min_pair_distance, bool)
                or not isinstance(self.min_pair_distance, int)
                or self.min_pair_distance < 1
            ):
                raise ValueError("min_pair_distance must be a positive integer")

    @property
    def resolved_min_pair_distance(self) -> int:
        if self.min_pair_distance is not None:
            return self.min_pair_distance
        return max(2, min(self.width, self.height) // 3)

    def to_dict(self) -> dict[str, int | float]:
        return {
            "width": self.width,
            "height": self.height,
            "braid_factor": self.braid_factor,
            "openness": self.openness,
            "min_pair_distance": self.resolved_min_pair_distance,
        }


@dataclass(frozen=True, slots=True)
class MapStats:
    """Graph and mission diagnostics for a ``GridMap``."""

    width: int
    height: int
    open_cells: int
    edges: int
    cycle_rank: int
    degree_distribution: dict[int, int]
    start_pickup_distance: int
    pickup_dropoff_distance: int
    start_dropoff_distance: int
    optimal_mission_length: int


def _is_positive_odd_int(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, int)
        and value >= 3
        and value % 2 == 1
    )


def _validate_size(width: int, height: int) -> None:
    if (
        isinstance(width, bool)
        or not isinstance(width, int)
        or isinstance(height, bool)
        or not isinstance(height, int)
    ):
        raise ValueError("width and height must be integers")
    if width < 7 or height < 7:
        raise ValueError("width and height must be at least 7")
    if width % 2 == 0 or height % 2 == 0:
        raise ValueError("width and height must be odd")


def _in_bounds(width: int, height: int, position: Position) -> bool:
    x, y = position
    return 0 <= x < width and 0 <= y < height


def _open_neighbors(
    width: int,
    height: int,
    walls: frozenset[Position] | set[Position],
    position: Position,
) -> list[tuple[Action, Position]]:
    result: list[tuple[Action, Position]] = []
    for action in Action:
        candidate = move(position, action)
        if _in_bounds(width, height, candidate) and candidate not in walls:
            result.append((action, candidate))
    return result


def _distances_from_walls(
    width: int,
    height: int,
    walls: frozenset[Position] | set[Position],
    origin: Position,
) -> dict[Position, int]:
    distances = {origin: 0}
    queue: deque[Position] = deque([origin])
    while queue:
        current = queue.popleft()
        for _, neighbor in _open_neighbors(width, height, walls, current):
            if neighbor not in distances:
                distances[neighbor] = distances[current] + 1
                queue.append(neighbor)
    return distances


@dataclass(frozen=True, slots=True)
class GridMap:
    """Immutable, validated warehouse definition using ``(x, y)`` coordinates."""

    width: int
    height: int
    walls: frozenset[Position]
    start: Position
    pickup: Position
    dropoff: Position
    seed: int

    def __post_init__(self) -> None:
        if not _is_positive_odd_int(self.width) or not _is_positive_odd_int(self.height):
            raise ValueError("GridMap width and height must be positive odd integers >= 3")

        # Validate closed outer border.
        for x in range(self.width):
            if (x, 0) not in self.walls or (x, self.height - 1) not in self.walls:
                raise ValueError("GridMap outer border must be completely closed")
        for y in range(self.height):
            if (0, y) not in self.walls or (self.width - 1, y) not in self.walls:
                raise ValueError("GridMap outer border must be completely closed")

        # Validate special positions are in bounds, open, and distinct.
        points = (self.start, self.pickup, self.dropoff)
        names = ("start", "pickup", "dropoff")
        for name, point in zip(names, points):
            if not self.in_bounds(point):
                raise ValueError(f"GridMap {name} position {point} is out of bounds")
            if point in self.walls:
                raise ValueError(f"GridMap {name} position {point} is inside a wall")
        if len(set(points)) != 3:
            raise ValueError("GridMap start, pickup, and dropoff must be distinct")

        # Validate connectivity of all open cells.
        reachable = _distances_from_walls(self.width, self.height, self.walls, self.start)
        open_count = (self.width * self.height) - sum(
            1 for cell in self.walls if self.in_bounds(cell)
        )
        if len(reachable) != open_count:
            raise ValueError("GridMap open cells must form a single connected component")

    def in_bounds(self, position: Position) -> bool:
        return _in_bounds(self.width, self.height, position)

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
        return _open_neighbors(self.width, self.height, self.walls, position)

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


def _distances(grid_map: GridMap, origin: Position) -> dict[Position, int]:
    return _distances_from_walls(grid_map.width, grid_map.height, grid_map.walls, origin)


def map_stats(grid_map: GridMap) -> MapStats:
    """Compute structural graph statistics and exact mission distances."""

    floor = grid_map.floor
    degree_counter: Counter[int] = Counter()
    edge_sum = 0
    for cell in floor:
        deg = len(grid_map.neighbors(cell))
        degree_counter[deg] += 1
        edge_sum += deg
    edges = edge_sum // 2
    cycle_rank = edges - len(floor) + 1

    dist_start = _distances(grid_map, grid_map.start)
    dist_pickup = _distances(grid_map, grid_map.pickup)
    sp = dist_start[grid_map.pickup]
    pd = dist_pickup[grid_map.dropoff]
    sd = dist_start[grid_map.dropoff]

    return MapStats(
        width=grid_map.width,
        height=grid_map.height,
        open_cells=len(floor),
        edges=edges,
        cycle_rank=cycle_rank,
        degree_distribution={deg: degree_counter[deg] for deg in sorted(degree_counter)},
        start_pickup_distance=sp,
        pickup_dropoff_distance=pd,
        start_dropoff_distance=sd,
        optimal_mission_length=sp + pd,
    )


def _interior_wall_candidates(
    width: int,
    height: int,
    walls: set[Position],
    cell: Position,
) -> list[Position]:
    """Return interior walls adjacent to ``cell`` that connect to another open cell."""

    candidates: list[Position] = []
    cx, cy = cell
    for action in Action:
        dx, dy = action.delta
        wx, wy = cx + dx, cy + dy
        nx, ny = cx + 2 * dx, cy + 2 * dy
        if (
            1 <= wx < width - 1
            and 1 <= wy < height - 1
            and (wx, wy) in walls
            and 1 <= nx < width - 1
            and 1 <= ny < height - 1
            and (nx, ny) not in walls
        ):
            candidates.append((wx, wy))
    return candidates


def _select_mission(
    width: int,
    height: int,
    walls: frozenset[Position],
    min_pair_distance: int,
    rng: random.Random,
) -> tuple[Position, Position, Position]:
    """Choose distinct (start, pickup, dropoff) with guaranteed graph separation."""

    floor = sorted(
        (x, y)
        for y in range(1, height - 1)
        for x in range(1, width - 1)
        if (x, y) not in walls
    )
    if len(floor) < 3:
        raise ValueError("map has fewer than 3 open cells")

    # Try multiple well-separated start candidates deterministically.
    anchor = rng.choice(floor)
    anchor_dist = _distances_from_walls(width, height, walls, anchor)
    farthest_dist = max(anchor_dist.values())
    far_candidates = sorted(p for p, d in anchor_dist.items() if d == farthest_dist)
    rng.shuffle(far_candidates)

    start_pool = far_candidates[:4]
    extra_pool = floor.copy()
    rng.shuffle(extra_pool)
    for cell in extra_pool[:24]:
        if cell not in start_pool:
            start_pool.append(cell)

    for start in start_pool:
        dist_start = _distances_from_walls(width, height, walls, start)
        eligible_pickup = sorted(
            p for p, d in dist_start.items() if p != start and d >= min_pair_distance
        )
        if not eligible_pickup:
            continue

        # Prefer well-separated pickups from the upper distance half.
        eligible_pickup.sort(key=lambda p: (dist_start[p], p))
        pickup_band = eligible_pickup[len(eligible_pickup) // 2 :]
        rng.shuffle(pickup_band)

        for pickup in pickup_band[:16]:
            dist_pickup = _distances_from_walls(width, height, walls, pickup)
            eligible_dropoff = sorted(
                d
                for d in floor
                if d != start
                and d != pickup
                and dist_start[d] >= min_pair_distance
                and dist_pickup[d] >= min_pair_distance
            )
            if not eligible_dropoff:
                continue
            # Prefer dropoffs with strong combined separation from start and pickup.
            eligible_dropoff.sort(
                key=lambda d: (dist_start[d] + dist_pickup[d], min(dist_start[d], dist_pickup[d]), d)
            )
            top_band = eligible_dropoff[len(eligible_dropoff) // 2 :]
            dropoff = rng.choice(top_band)
            return start, pickup, dropoff

    raise ValueError(
        f"cannot place (start, pickup, dropoff) with min_pair_distance={min_pair_distance} "
        f"on {width}x{height} map"
    )


def generate_map(
    width: int = 15,
    height: int = 15,
    seed: int = 0,
    *,
    braid_factor: float = 0.45,
    openness: float = 0.20,
    min_pair_distance: int | None = None,
    config: MapGenConfig | None = None,
) -> GridMap:
    """Generate a connected, cyclic warehouse map and separated mission."""

    if config is None:
        config = MapGenConfig(
            width=width,
            height=height,
            braid_factor=braid_factor,
            openness=openness,
            min_pair_distance=min_pair_distance,
        )
    else:
        width = config.width
        height = config.height

    rng = random.Random(seed)
    walls: set[Position] = {
        (x, y) for y in range(height) for x in range(width)
    }

    # 1. Carve a randomized DFS spanning tree over odd interior cells.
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

    # 2. Braid dead ends to introduce cycles and alternate paths.
    removed_extra = 0
    dead_ends = sorted(
        (x, y)
        for y in range(1, height - 1)
        for x in range(1, width - 1)
        if (x, y) not in walls and len(_open_neighbors(width, height, walls, (x, y))) == 1
    )
    rng.shuffle(dead_ends)
    for cell in dead_ends:
        if rng.random() <= config.braid_factor:
            wall_options = _interior_wall_candidates(width, height, walls, cell)
            if wall_options:
                walls.discard(rng.choice(wall_options))
                removed_extra += 1

    # 3. Open a variable fraction of remaining interior walls for openness & junctions.
    # Only open walls adjacent to at least one existing open cell so the floor
    # remains a single connected component by induction (no isolated islands).
    interior_walls = sorted(
        (x, y)
        for y in range(1, height - 1)
        for x in range(1, width - 1)
        if (x, y) in walls
    )
    if config.openness > 0.0 and interior_walls:
        # Vary per-map openness across seeds to avoid constant floor sizes.
        effective_openness = rng.uniform(0.25 * config.openness, config.openness)
        target_open = int(round(len(interior_walls) * effective_openness))
        if target_open > 0:
            rng.shuffle(interior_walls)
            opened = 0
            pending = list(interior_walls)
            while opened < target_open and pending:
                next_pending: list[Position] = []
                progressed = False
                for wall in pending:
                    if opened >= target_open:
                        break
                    if _open_neighbors(width, height, walls, wall):
                        walls.discard(wall)
                        opened += 1
                        removed_extra += 1
                        progressed = True
                    else:
                        next_pending.append(wall)
                if not progressed:
                    break
                pending = next_pending

    # Ensure at least one cycle whenever braiding or openness is enabled.
    if removed_extra == 0 and (config.braid_factor > 0.0 or config.openness > 0.0):
        fallback_walls = [
            cell
            for cell in sorted(
                (x, y)
                for y in range(1, height - 1)
                for x in range(1, width - 1)
                if (x, y) in walls
            )
            if len(_open_neighbors(width, height, walls, cell)) >= 2
        ]
        if fallback_walls:
            walls.discard(rng.choice(fallback_walls))

    frozen_walls = frozenset(walls)
    start, pickup, dropoff = _select_mission(
        width,
        height,
        frozen_walls,
        config.resolved_min_pair_distance,
        rng,
    )

    return GridMap(
        width=width,
        height=height,
        walls=frozen_walls,
        start=start,
        pickup=pickup,
        dropoff=dropoff,
        seed=seed,
    )
