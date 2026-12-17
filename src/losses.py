"""Custom cost-sensitive loss functions for predictive maintenance."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class AsymmetricBCELoss(nn.Module):
    """Asymmetric binary cross-entropy loss operating on raw logits.

    Reflects industrial predictive maintenance economics where missing an
    actual failure (False Negative, e.g. $1,500) is substantially more costly
    than triggering an unnecessary inspection (False Positive, e.g. $100).

    Uses ``F.binary_cross_entropy_with_logits`` with per-sample weights for
    numerical stability.
    """

    def __init__(
        self,
        fn_weight: float = 15.0,
        fp_weight: float = 1.0,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        if fn_weight <= 0 or fp_weight <= 0:
            raise ValueError("fn_weight and fp_weight must be strictly positive.")
        if reduction not in {"mean", "sum", "none"}:
            raise ValueError(f"Unsupported reduction: {reduction}")
        self.fn_weight = float(fn_weight)
        self.fp_weight = float(fp_weight)
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.to(device=logits.device, dtype=logits.dtype).view_as(logits)
        sample_weights = targets * self.fn_weight + (1.0 - targets) * self.fp_weight
        return F.binary_cross_entropy_with_logits(
            logits,
            targets,
            weight=sample_weights,
            reduction=self.reduction,
        )
