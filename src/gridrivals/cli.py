"""Command-line entry point."""

from __future__ import annotations

import argparse
from pathlib import Path

from .agents import AStarAgent
from .dataset import (
    generate_demonstrations,
    load_manifest_seeds,
    validate_disjoint_seeds,
)
from .env import GridRivalsEnv
from .mapgen import MapGenConfig, generate_map


def run_demo(args: argparse.Namespace) -> int:
    from .render import save_replay

    config = MapGenConfig(
        width=args.width,
        height=args.height,
        braid_factor=args.braid_factor,
        openness=args.openness,
    )
    grid_map = generate_map(seed=args.seed, config=config)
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
    config = MapGenConfig(
        width=args.width,
        height=args.height,
        braid_factor=args.braid_factor,
        openness=args.openness,
        min_pair_distance=args.min_pair_distance,
    )
    summary = generate_demonstrations(
        seeds=args.seeds,
        output=args.output,
        split=args.split,
        map_config=config,
        reject_overlap_with=args.reject_overlap_with,
    )
    print(f"split={summary.split} maps={summary.maps} examples={summary.examples}")
    print(f"multi_optimal_examples={summary.multi_optimal_examples}")
    print(f"shape=({summary.examples}, 5, {summary.height}, {summary.width})")
    print(f"manifest_sha256={summary.manifest_sha256}")
    print(f"dataset_sha256={summary.dataset_sha256}")
    print(f"dataset={summary.output.resolve()}")
    print(f"metadata={summary.metadata_path.resolve()}")
    return 0


def run_validate_splits(args: argparse.Namespace) -> int:
    loaded: list[tuple[str, list[int]]] = [
        load_manifest_seeds(path) for path in args.manifests
    ]
    for i in range(len(loaded)):
        for j in range(i + 1, len(loaded)):
            validate_disjoint_seeds(
                loaded[i][1],
                loaded[j][1],
                left_name=loaded[i][0],
                right_name=loaded[j][0],
            )
    print(f"validated {len(loaded)} disjoint manifests")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gridrivals")
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo = subparsers.add_parser("demo", help="solve and render one warehouse")
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--width", type=int, default=15)
    demo.add_argument("--height", type=int, default=15)
    demo.add_argument("--braid-factor", type=float, default=0.45)
    demo.add_argument("--openness", type=float, default=0.20)
    demo.add_argument("--cell-size", type=int, default=32)
    demo.add_argument("--output", type=Path, default=Path("artifacts/demo.gif"))
    demo.set_defaults(handler=run_demo)

    dataset = subparsers.add_parser(
        "dataset", help="generate optimal multi-hot demonstrations"
    )
    dataset.add_argument("--split", type=str, default="train")
    dataset.add_argument("--seeds", type=_parse_seed_range, default=range(0, 50))
    dataset.add_argument("--width", type=int, default=15)
    dataset.add_argument("--height", type=int, default=15)
    dataset.add_argument("--braid-factor", type=float, default=0.45)
    dataset.add_argument("--openness", type=float, default=0.20)
    dataset.add_argument("--min-pair-distance", type=int, default=None)
    dataset.add_argument(
        "--reject-overlap-with",
        type=Path,
        action="append",
        default=[],
        help="manifest/metadata JSON whose seeds must be disjoint from this split",
    )
    dataset.add_argument(
        "--output", type=Path, default=Path("artifacts/train.npz")
    )
    dataset.set_defaults(handler=run_dataset)

    validate = subparsers.add_parser(
        "validate-splits",
        help="verify that two or more dataset manifests have disjoint seeds",
    )
    validate.add_argument("manifests", nargs="+", type=Path)
    validate.set_defaults(handler=run_validate_splits)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
