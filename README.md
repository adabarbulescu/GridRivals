# GridRivals

GridRivals is a small, reproducible game arena for comparing neural networks
designed by a human and by several LLMs. Every contestant receives the same
observations, training data, compute budget, and hidden evaluation maps.

The first milestone is deliberately non-neural: a deterministic environment,
procedural solvable maps, an optimal A* teacher, and replay rendering. This
keeps game bugs separate from model bugs before training begins.

## The game

A courier bot starts in a procedurally generated warehouse. It must:

1. reach the parcel;
2. pick it up automatically;
3. reach the delivery point;
4. avoid walls and finish within the step budget.

The map is encoded as image-like channels so a compact CNN can learn from it
later. A* supplies optimal demonstrations for supervised imitation learning.

## Quick start

```bash
cd gridrivals
python -m pip install -e .
gridrivals demo --seed 42 --width 15 --height 15 --output artifacts/demo.gif
gridrivals dataset --seeds 0:50 --output artifacts/demonstrations.npz
python -m unittest discover -s tests -v
```

Without installing the package:

```bash
PYTHONPATH=src python -m gridrivals demo --seed 42
```

The demo prints the generated warehouse, solves it optimally, verifies the
delivery, and writes an animated replay.

## Observation contract

`GridRivalsEnv.observation()` returns:

- `grid`: five channels with shape `(5, height, width)`: walls, traversable
  cells, agent, uncollected parcel, and delivery point;
- `state`: `[carrying, normalized_step_count]`.

Contestant networks never receive A* output during evaluation.

## Roadmap

- [x] Deterministic game state and rewards
- [x] Connected procedural warehouses
- [x] Optimal A* teacher for pickup-and-delivery missions
- [x] GIF replay renderer
- [x] Core correctness tests
- [ ] Demonstration dataset generator with multi-optimal labels
- [ ] AdaNet: the human-designed CNN
- [ ] Standard contestant interface and parameter budget
- [ ] LLM-designed network submissions
- [ ] Hidden-map tournament and leaderboard

The tournament rules live in
[`docs/tournament-contract.md`](docs/tournament-contract.md).

