"""Pillow renderer for deterministic screenshots and replay GIFs."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw

from .env import Snapshot
from .mapgen import GridMap

COLORS = {
    "wall": "#18222f",
    "floor": "#edf1f5",
    "grid": "#d2d9e1",
    "start": "#8e9aaf",
    "pickup": "#ffb703",
    "dropoff": "#2a9d8f",
    "agent": "#7b2cbf",
    "agent_carrying": "#d000ff",
    "delivered": "#06d6a0",
}


def render_frame(
    grid_map: GridMap,
    snapshot: Snapshot,
    cell_size: int = 32,
) -> Image.Image:
    image = Image.new(
        "RGB",
        (grid_map.width * cell_size, grid_map.height * cell_size),
        COLORS["floor"],
    )
    draw = ImageDraw.Draw(image)

    for y in range(grid_map.height):
        for x in range(grid_map.width):
            left = x * cell_size
            top = y * cell_size
            box = (left, top, left + cell_size - 1, top + cell_size - 1)
            position = (x, y)
            fill = COLORS["wall"] if position in grid_map.walls else COLORS["floor"]
            draw.rectangle(box, fill=fill, outline=COLORS["grid"])

    def inset(position: tuple[int, int], margin: int = 7) -> tuple[int, int, int, int]:
        x, y = position
        margin = min(margin, max(1, (cell_size - 2) // 3))
        return (
            x * cell_size + margin,
            y * cell_size + margin,
            (x + 1) * cell_size - margin,
            (y + 1) * cell_size - margin,
        )

    draw.ellipse(inset(grid_map.start, 10), fill=COLORS["start"])
    if not snapshot.carrying:
        draw.rectangle(inset(grid_map.pickup, 8), fill=COLORS["pickup"])
    draw.rounded_rectangle(
        inset(grid_map.dropoff, 6),
        radius=5,
        fill=COLORS["delivered"] if snapshot.delivered else COLORS["dropoff"],
    )
    draw.ellipse(
        inset(snapshot.position, 5),
        fill=(
            COLORS["agent_carrying"] if snapshot.carrying else COLORS["agent"]
        ),
        outline="white",
        width=2,
    )
    return image


def save_replay(
    grid_map: GridMap,
    snapshots: Iterable[Snapshot],
    output: str | Path,
    cell_size: int = 32,
    frame_ms: int = 90,
) -> Path:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frames = [render_frame(grid_map, state, cell_size=cell_size) for state in snapshots]
    if not frames:
        raise ValueError("cannot render an empty replay")
    frames[0].save(
        output,
        save_all=True,
        append_images=frames[1:],
        duration=frame_ms,
        loop=0,
        optimize=False,
    )
    return output

