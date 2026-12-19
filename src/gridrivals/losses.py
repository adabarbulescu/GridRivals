from __future__ import annotations

import torch
from torch import Tensor, nn


class OptimalSetLoss(nn.Module):
    """Loss for states that may have multiple equally optimal actions."""

    def forward(self, logits: Tensor, optimal_actions: Tensor) -> Tensor:
        if logits.shape != optimal_actions.shape:
            raise ValueError(
                f"logits and optimal_actions must have identical shapes, "
                f"got {tuple(logits.shape)} and {tuple(optimal_actions.shape)}"
            )

        optimal_mask = optimal_actions.to(dtype=torch.bool)
        log_probabilities = torch.log_softmax(logits, dim=1)

        masked_log_probabilities = log_probabilities.masked_fill(
            ~optimal_mask,
            -torch.inf,
        )

        optimal_log_probability = torch.logsumexp(
            masked_log_probabilities,
            dim=1,
        )

        return -optimal_log_probability.mean()
