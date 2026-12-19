"""Canonical observation contract v2 encoder shared by env and dataset code.

Observation contract v2:
    - Shape: ``(5, height, width)``
    - Dtype: ``np.float32``
    - Value range: binary ``{0.0, 1.0}``
    - Channels:
        0. ``walls`` — 1.0 on wall cells, 0.0 on open cells.
        1. ``agent`` — 1.0 at the agent's current position.
        2. ``pickup`` — 1.0 at the pickup position while uncollected; all zeros after pickup.
        3. ``dropoff`` — 1.0 at the delivery position.
        4. ``carrying`` — entire plane filled with 1.0 when carrying, 0.0 otherwise.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .mapgen import GridMap
from .types import Position

OBSERVATION_VERSION = 2
OBSERVATION_CHANNELS: tuple[str, ...] = (
    "walls",
    "agent",
    "pickup",
    "dropoff",
    "carrying",
)
NUM_CHANNELS = len(OBSERVATION_CHANNELS)


def encode_observation(
    grid_map: GridMap,
    position: Position,
    carrying: bool,
) -> NDArray[np.float32]:
    """Encode a mission state into the canonical v2 ``(5, H, W)`` float32 tensor."""

    if not grid_map.is_open(position):
        raise ValueError(f"agent position {position} must be an open cell in bounds")

    obs = np.zeros((NUM_CHANNELS, grid_map.height, grid_map.width), dtype=np.float32)

    for wx, wy in grid_map.walls:
        if 0 <= wx < grid_map.width and 0 <= wy < grid_map.height:
            obs[0, wy, wx] = 1.0

    obs[1, position[1], position[0]] = 1.0
    if not carrying:
        obs[2, grid_map.pickup[1], grid_map.pickup[0]] = 1.0
    obs[3, grid_map.dropoff[1], grid_map.dropoff[0]] = 1.0
    if carrying:
        obs[4].fill(1.0)

    return obs


def grids_to_float32(grids: NDArray[np.generic]) -> NDArray[np.float32]:
    """Convert stored observation arrays to canonical float32 model inputs."""

    arr = np.asarray(grids, dtype=np.float32)
    if arr.ndim == 3:
        if arr.shape[0] != NUM_CHANNELS:
            raise ValueError(
                f"expected {NUM_CHANNELS} channels in (C, H, W) grid, got {arr.shape}"
            )
    elif arr.ndim == 4:
        if arr.shape[1] != NUM_CHANNELS:
            raise ValueError(
                f"expected {NUM_CHANNELS} channels in (N, C, H, W) grids, got {arr.shape}"
            )
    else:
        raise ValueError(f"expected 3D or 4D observation array, got shape {arr.shape}")
    return arr
