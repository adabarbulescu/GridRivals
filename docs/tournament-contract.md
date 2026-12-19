# Tournament contract (draft)

This document freezes the comparison boundary before any contestant sees the
hidden evaluation maps.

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
7. invalid actions count as collisions and consume a step;
8. a submission that violates the interface or budget is disqualified, not
   silently repaired.

Primary metrics are mission success rate, path efficiency against A*, collision
rate, robustness across seeds, parameter count, and inference latency.

## Open track

The later open track may change architecture, loss, optimizer, and training
strategy while keeping the environment and total compute budget fixed. Its
results are entertaining but are not interpreted as a controlled architecture
comparison.

