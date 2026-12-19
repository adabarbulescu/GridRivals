"""GridRivals game environment and training arena."""

from .agents import AStarAgent
from .env import GridRivalsEnv, StepResult
from .mapgen import GridMap, MapGenConfig, MapStats, generate_map, map_stats
from .observation import (
    NUM_CHANNELS,
    OBSERVATION_CHANNELS,
    OBSERVATION_VERSION,
    encode_observation,
    grids_to_float32,
)
from .types import Action, Position

__all__ = [
    "AStarAgent",
    "Action",
    "GridMap",
    "GridRivalsEnv",
    "MapGenConfig",
    "MapStats",
    "NUM_CHANNELS",
    "OBSERVATION_CHANNELS",
    "OBSERVATION_VERSION",
    "Position",
    "StepResult",
    "encode_observation",
    "generate_map",
    "grids_to_float32",
    "map_stats",
]

__version__ = "0.2.0"
