"""Post-hoc Temperature Scaling calibration, calibration metrics, and cost optimization."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

FN_COST = 1500.0
FP_COST = 100.0


class TemperatureScaler(nn.Module):
    """Single-parameter post-hoc Temperature Scaling for binary logits."""

    def __init__(self, init_temperature: float = 1.0) -> None:
        super().__init__()
        self.temperature = nn.Parameter(torch.tensor([float(init_temperature)], dtype=torch.float32))

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        temp = torch.clamp(self.temperature, min=1e-4)
        return logits / temp

    def fit(
        self,
        val_logits: torch.Tensor,
        val_targets: torch.Tensor,
        lr: float = 0.05,
        max_iter: int = 100,
    ) -> float:
        """Fit temperature on validation logits via LBFGS minimizing NLL (BCEWithLogitsLoss)."""
        device = self.temperature.device
        logits = val_logits.detach().to(device=device, dtype=torch.float32).reshape(-1, 1)
        targets = val_targets.detach().to(device=device, dtype=torch.float32).reshape(-1, 1)

        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.LBFGS(
            [self.temperature],
            lr=lr,
            max_iter=max_iter,
            line_search_fn="strong_wolfe",
        )

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            scaled_logits = self.forward(logits)
            loss = criterion(scaled_logits, targets)
            loss.backward()
            return loss

        optimizer.step(closure)
        with torch.no_grad():
            self.temperature.clamp_(min=1e-4)

        return float(self.temperature.item())

    @torch.no_grad()
    def predict_proba(self, logits: torch.Tensor) -> np.ndarray:
        """Return calibrated failure probabilities as a 1D NumPy array."""
        scaled = self.forward(logits.to(device=self.temperature.device, dtype=torch.float32))
        return torch.sigmoid(scaled).cpu().numpy().reshape(-1)


def compute_reliability_bins(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, np.ndarray]:
    """Compute uniform-width reliability bin statistics over [0, 1]."""
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64).reshape(-1), 0.0, 1.0)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    bin_accs = np.full(n_bins, np.nan, dtype=np.float64)
    bin_confs = np.full(n_bins, np.nan, dtype=np.float64)
    bin_counts = np.zeros(n_bins, dtype=np.int64)

    for idx in range(n_bins):
        low, high = bin_edges[idx], bin_edges[idx + 1]
        if idx == 0:
            mask = (y_prob >= low) & (y_prob <= high)
        else:
            mask = (y_prob > low) & (y_prob <= high)
        count = int(np.sum(mask))
        bin_counts[idx] = count
        if count > 0:
            bin_accs[idx] = float(np.mean(y_true[mask]))
            bin_confs[idx] = float(np.mean(y_prob[mask]))

    return {
        "bin_edges": bin_edges,
        "bin_centers": bin_centers,
        "bin_accs": bin_accs,
        "bin_confs": bin_confs,
        "bin_counts": bin_counts,
    }


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) using uniform bins."""
    stats = compute_reliability_bins(y_true, y_prob, n_bins=n_bins)
    counts = stats["bin_counts"]
    total = int(np.sum(counts))
    if total == 0:
        return 0.0

    ece = 0.0
    for acc, conf, count in zip(stats["bin_accs"], stats["bin_confs"], counts):
        if count > 0:
            ece += (count / total) * abs(acc - conf)
    return float(ece)


def compute_brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute Brier score (mean squared error of predicted probabilities)."""
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_prob = np.asarray(y_prob, dtype=np.float64).reshape(-1)
    return float(np.mean((y_prob - y_true) ** 2))


def compute_operational_cost(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
    fn_cost: float = FN_COST,
    fp_cost: float = FP_COST,
) -> Dict[str, float]:
    """Compute operational maintenance cost: total_cost = FN * 1500 + FP * 100."""
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_prob = np.asarray(y_prob, dtype=np.float64).reshape(-1)
    y_pred = (y_prob >= threshold).astype(np.int64)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    total_cost = float(fn * fn_cost + fp * fp_cost)

    return {
        "threshold": float(threshold),
        "tp": tp,
        "tn": tn,
        "fn": fn,
        "fp": fp,
        "total_cost": total_cost,
    }


def find_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    fn_cost: float = FN_COST,
    fp_cost: float = FP_COST,
    num_steps: int = 99,
) -> Tuple[float, float, List[Dict[str, float]]]:
    """Sweep thresholds from 0.01 to 0.99 on validation probabilities to minimize cost.

    Returns:
        best_threshold: Threshold minimizing validation operational cost.
        best_cost: Minimum operational cost achieved on the validation split.
        sweep_results: Per-threshold cost records across the sweep.
    """
    thresholds = np.linspace(0.01, 0.99, num_steps)
    sweep_results = [
        compute_operational_cost(
            y_true=y_true,
            y_prob=y_prob,
            threshold=float(t),
            fn_cost=fn_cost,
            fp_cost=fp_cost,
        )
        for t in thresholds
    ]

    min_cost = min(item["total_cost"] for item in sweep_results)
    # Tie-break toward the theoretical Bayes-optimal threshold fp_cost / (fn_cost + fp_cost)
    bayes_opt = fp_cost / (fn_cost + fp_cost)
    tied = [item for item in sweep_results if item["total_cost"] == min_cost]
    best_item = min(tied, key=lambda item: abs(item["threshold"] - bayes_opt))

    return float(best_item["threshold"]), float(best_item["total_cost"]), sweep_results
