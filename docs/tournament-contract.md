# Tournament contract (v0.2)

This document freezes the comparison boundary before any contestant sees the
hidden evaluation maps.

## Observation contract v2

Every contestant receives the exact output of the canonical encoder
`gridrivals.observation.encode_observation` (and `load_dataset()` offline):

- shape `(5, height, width)` (default tournament map size `15x15`),
- dtype `float32`, binary values in `{0.0, 1.0}`,
- channels:
  0. `walls`,
  1. `agent`,
  2. `pickup` (zero after collection),
  3. `dropoff`,
  4. `carrying` (full plane of `0.0` or `1.0`).

Map seeds, step counts, A* outputs, and privileged paths are never provided as
model inputs.

## Dataset and split policy

- Training and validation datasets cover **all valid non-terminal states**
  (both pre-pickup and post-pickup recovery positions) with multi-hot labels
  verified against exact shortest-path distances.
- Duplicate seeds within a split are rejected.
- Train and validation seed manifests must be explicitly disjoint and recorded
  with SHA-256 checksums (`manifest_sha256` and `dataset_sha256`).
- Hidden tournament evaluation maps are generated only after all submissions are
  frozen and are never committed or published alongside training manifests.

## Controlled architecture track

Each contestant may provide only a PyTorch `nn.Module` implementing the
published input/output contract. The harness owns data generation, optimizer,
training schedule, checkpoint selection, seeds, and evaluation.

Rules:

1. weights start from random initialization;
2. no pretrained models, external data, or network access;
3. at most 100,000 trainable parameters;
4. no calls to the A* teacher at inference time;
5. fixed training maps and three published training seeds;
6. hidden maps are generated only after all submissions are frozen;
7. invalid actions (out-of-range ints, bools, or non-ints) count as collisions,
   leave the agent in place, and consume a step;
8. a submission that violates the interface or budget is disqualified, not
   silently repaired.

Primary metrics are mission success rate, path efficiency against A*, collision
rate, robustness across seeds, parameter count, and inference latency.

## Open track

The later open track may change architecture, loss, optimizer, and training
strategy while keeping the environment and total compute budget fixed. Its
results are entertaining but are not interpreted as a controlled architecture
comparison.
