"""GridRivals game environment and training arena."""

from .agents import AStarAgent
from .env import GridRivalsEnv, StepResult
from .mapgen import GridMap, generate_map
from .types import Action, Position

__all__ = [
    "AStarAgent",
    "Action",
    "GridMap",
    "GridRivalsEnv",
    "Position",
    "StepResult",
    "generate_map",
]

__version__ = "0.1.0"

