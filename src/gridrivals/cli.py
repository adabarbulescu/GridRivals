"""Command-line entry point."""

from __future__ import annotations

import argparse
from pathlib import Path

from .agents import AStarAgent
from .dataset import generate_demonstrations
from .env import GridRivalsEnv
from .mapgen import generate_map
from .render import save_replay


def run_demo(args: argparse.Namespace) -> int:
    grid_map = generate_map(width=args.width, height=args.height, seed=args.seed)
    env = GridRivalsEnv(grid_map)
    agent = AStarAgent()
    agent.reset(env)

    total_reward = 0.0
    collisions = 0
    while not env.delivered:
        result = env.step(agent.act())
        total_reward += result.reward
        collisions += int(result.collision)
        if result.truncated:
            raise RuntimeError("A* teacher exceeded the environment step budget")

    output = save_replay(grid_map, env.history, args.output, cell_size=args.cell_size)
    print(grid_map.to_ascii(agent=env.position, carrying=env.carrying))
    print()
    print(f"seed={args.seed} map={args.width}x{args.height}")
    print(f"optimal_steps={agent.plan_length} collisions={collisions}")
    print(f"reward={total_reward:.2f} delivered={env.delivered}")
    print(f"replay={output.resolve()}")
    return 0


def _parse_seed_range(value: str) -> range:
    try:
        start_text, stop_text = value.split(":", maxsplit=1)
        start, stop = int(start_text), int(stop_text)
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError("seeds must use START:STOP") from exc
    if stop <= start:
        raise argparse.ArgumentTypeError("seed STOP must be greater than START")
    return range(start, stop)


def run_dataset(args: argparse.Namespace) -> int:
    summary = generate_demonstrations(
        seeds=args.seeds,
        output=args.output,
        width=args.width,
        height=args.height,
    )
    print(f"maps={summary.maps} examples={summary.examples}")
    print(f"shape=({summary.examples}, 5, {summary.height}, {summary.width})")
    print(f"dataset={summary.output.resolve()}")
    print(f"metadata={summary.output.with_suffix('.json').resolve()}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gridrivals")
    subparsers = parser.add_subparsers(dest="command", required=True)
    demo = subparsers.add_parser("demo", help="solve and render one warehouse")
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--width", type=int, default=15)
    demo.add_argument("--height", type=int, default=15)
    demo.add_argument("--cell-size", type=int, default=32)
    demo.add_argument("--output", type=Path, default=Path("artifacts/demo.gif"))
    demo.set_defaults(handler=run_demo)

    dataset = subparsers.add_parser(
        "dataset", help="generate optimal teacher demonstrations"
    )
    dataset.add_argument("--seeds", type=_parse_seed_range, default=range(0, 50))
    dataset.add_argument("--width", type=int, default=15)
    dataset.add_argument("--height", type=int, default=15)
    dataset.add_argument(
        "--output", type=Path, default=Path("artifacts/demonstrations.npz")
    )
    dataset.set_defaults(handler=run_dataset)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())

