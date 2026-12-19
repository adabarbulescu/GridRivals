# GridRivals

GridRivals is a small, reproducible game arena for comparing neural networks
designed by a human and by several LLMs. Every contestant receives the same
observations, training data, compute budget, and hidden evaluation maps.

v0.2 freezes the core environment, diverse cyclic map generation, observation
contract v2, and leakage-safe multi-hot dataset generation before any neural
network training begins.

## The game

A courier bot starts in a procedurally generated warehouse. It must:

1. reach the parcel;
2. pick it up automatically;
3. reach the delivery point;
4. avoid walls and finish within the step budget.

Generated maps are connected, cyclic warehouses with configurable `braid_factor`,
`openness`, and graph-distance `min_pair_distance` separation between `start`,
`pickup`, and `dropoff`.

## Installation

### Arch Linux (virtual environment)

```bash
cd ~/projects/GridRivals
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[render]"
```

Core headless simulation and dataset generation depend only on `numpy`;
`Pillow` is isolated under the optional `render` extra.

### Google Colab

```bash
%pip install -e ".[train]"
```

(Or install from the repository root without the `render` extra for headless
training.)

## Quick start

```bash
cd ~/projects/GridRivals
gridrivals demo --seed 42 --width 15 --height 15 --output artifacts/demo.gif

gridrivals dataset \
  --split train \
  --seeds 0:1000 \
  --output artifacts/train.npz

gridrivals dataset \
  --split validation \
  --seeds 10000:10200 \
  --reject-overlap-with artifacts/train.json \
  --output artifacts/validation.npz

gridrivals validate-splits artifacts/train.json artifacts/validation.json

python -m unittest discover -s tests -v
```

Without installing the package:

```bash
PYTHONPATH=src python -m gridrivals demo --seed 42
```

## Observation contract v2

`encode_observation` and `GridRivalsEnv.observation()` both return a single
`np.ndarray` with:

- **Shape:** `(5, height, width)`
- **Dtype:** `np.float32`
- **Range:** binary `{0.0, 1.0}`
- **Channel order:**
  0. `walls` — `1.0` on wall cells, `0.0` on open cells;
  1. `agent` — `1.0` at the agent's current position;
  2. `pickup` — `1.0` at the parcel position while uncollected, all zeros after pickup;
  3. `dropoff` — `1.0` at the delivery point;
  4. `carrying` — entire plane filled with `1.0` when carrying, `0.0` otherwise.

The redundant `floor` channel and normalized step count are excluded from model
inputs. Offline datasets store compact `uint8` arrays and are always converted
through the single shared loader `gridrivals.dataset.load_dataset()`, which
returns canonical `float32` grids and multi-hot `float32` labels.

Contestant networks never receive A* output, map seeds, or privileged paths
during evaluation.

## Roadmap

- [x] Deterministic game state, invariants, and rewards
- [x] Connected, cyclic procedural warehouses with separation guarantees
- [x] Optimal A* teacher for pickup-and-delivery missions
- [x] Observation contract v2 shared across online env and offline datasets
- [x] Optional GIF replay renderer
- [x] Leakage-safe demonstration dataset generator with all-state multi-optimal labels
- [x] Core correctness and stress tests
- [ ] AdaNet: the human-designed CNN
- [ ] Standard contestant interface and parameter budget
- [ ] LLM-designed network submissions
- [ ] Hidden-map tournament and leaderboard

The tournament rules live in
[`docs/tournament-contract.md`](docs/tournament-contract.md).
