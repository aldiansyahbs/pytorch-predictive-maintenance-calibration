"""Evaluation, post-hoc Temperature Scaling, MLflow logging, and plotting script."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.calibration import (
    FN_COST,
    FP_COST,
    TemperatureScaler,
    compute_brier_score,
    compute_ece,
    compute_operational_cost,
    compute_reliability_bins,
    find_optimal_threshold,
)
from src.features import DEFAULT_DATA_PATH, DEFAULT_SEED, load_and_preprocess_data, set_seed
from src.model import ResidualMLP

EXPERIMENT_NAME = "predictive-maintenance-calibration"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MLRUNS_DIR = PROJECT_ROOT / "mlruns"

plt.rcParams.update(
    {
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "legend.fontsize": 9.5,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def load_checkpoint_model(checkpoint_path: Path, device: torch.device) -> Tuple[ResidualMLP, Dict[str, Any]]:
    """Load saved ResidualMLP checkpoint."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}. Run `python src/train.py` first."
        )
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = ResidualMLP(**ckpt["model_config"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def predict_logits(model: ResidualMLP, features: np.ndarray, device: torch.device) -> torch.Tensor:
    """Compute raw model logits for a feature matrix."""
    model.eval()
    x_tensor = torch.tensor(features, dtype=torch.float32, device=device)
    logits = model(x_tensor).cpu()
    return logits


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> Dict[str, Any]:
    """Compute discrimination, calibration, and operational cost metrics."""
    y_true_int = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_prob_arr = np.asarray(y_prob, dtype=np.float64).reshape(-1)

    pr_auc = float(average_precision_score(y_true_int, y_prob_arr))
    roc_auc = float(roc_auc_score(y_true_int, y_prob_arr))
    brier = compute_brier_score(y_true_int, y_prob_arr)
    ece = compute_ece(y_true_int, y_prob_arr, n_bins=10)
    cost_info = compute_operational_cost(
        y_true=y_true_int,
        y_prob=y_prob_arr,
        threshold=threshold,
        fn_cost=FN_COST,
        fp_cost=FP_COST,
    )

    return {
        "threshold": float(threshold),
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "brier_score": brier,
        "ece": ece,
        "false_negatives": int(cost_info["fn"]),
        "false_positives": int(cost_info["fp"]),
        "true_positives": int(cost_info["tp"]),
        "true_negatives": int(cost_info["tn"]),
        "total_operational_cost": float(cost_info["total_cost"]),
    }


def plot_reliability_diagram(
    y_test: np.ndarray,
    model_outputs: Dict[str, Dict[str, Any]],
    save_path: Path,
) -> None:
    """Save side-by-side reliability diagrams before vs after Temperature Scaling."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2), dpi=300, sharey=True)

    panel_specs = [
        ("baseline_bce", "Baseline BCE"),
        ("asymmetric_loss_15x", "Asymmetric Loss (15x)"),
    ]

    for ax, (key, title) in zip(axes, panel_specs):
        out = model_outputs[key]
        raw_probs = out["test_probs_raw"]
        cal_probs = out["test_probs_cal"]
        raw_ece = out["raw_metrics"]["ece"]
        cal_ece = out["cal_metrics"]["ece"]
        temp = out["temperature"]

        raw_bins = compute_reliability_bins(y_test, raw_probs, n_bins=10)
        cal_bins = compute_reliability_bins(y_test, cal_probs, n_bins=10)

        raw_valid = raw_bins["bin_counts"] > 0
        cal_valid = cal_bins["bin_counts"] > 0

        ax.plot([0, 1], [0, 1], linestyle="--", color="#666666", linewidth=1.2, label="Perfect calibration")
        ax.plot(
            raw_bins["bin_confs"][raw_valid],
            raw_bins["bin_accs"][raw_valid],
            marker="o",
            linewidth=2.0,
            markersize=6.5,
            color="#D95F02",
            label=f"Uncalibrated (ECE = {raw_ece:.4f})",
        )
        ax.plot(
            cal_bins["bin_confs"][cal_valid],
            cal_bins["bin_accs"][cal_valid],
            marker="s",
            linewidth=2.0,
            markersize=6.5,
            color="#1B9E77",
            label=f"Temp Scaled, T={temp:.2f} (ECE = {cal_ece:.4f})",
        )

        ax.set_title(title, pad=10, fontweight="bold")
        ax.set_xlabel("Mean Predicted Failure Probability")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(True, linestyle=":", alpha=0.55)
        ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92)

    axes[0].set_ylabel("Empirical Failure Fraction")
    fig.suptitle(
        "Holdout Test Reliability Diagrams (10 Uniform Bins): Before vs. After Temperature Scaling",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_pr_curve(
    y_test: np.ndarray,
    model_outputs: Dict[str, Dict[str, Any]],
    save_path: Path,
) -> None:
    """Save Precision-Recall curves comparing Baseline BCE vs Asymmetric Loss on test set."""
    fig, ax = plt.subplots(figsize=(7.6, 5.6), dpi=300)

    specs = [
        ("baseline_bce", "Baseline BCE", "#2B5C8F", "-"),
        ("asymmetric_loss_15x", "Asymmetric Loss (15x)", "#C44E52", "-"),
    ]

    for key, label, color, linestyle in specs:
        probs = model_outputs[key]["test_probs_cal"]
        pr_auc = model_outputs[key]["cal_metrics"]["pr_auc"]
        precision, recall, _ = precision_recall_curve(y_test, probs)
        ax.plot(
            recall,
            precision,
            color=color,
            linestyle=linestyle,
            linewidth=2.2,
            label=f"{label} (PR-AUC = {pr_auc:.4f})",
        )

    prevalence = float(np.mean(y_test))
    ax.axhline(
        prevalence,
        color="#666666",
        linestyle="--",
        linewidth=1.2,
        label=f"No-Skill Baseline (prevalence = {prevalence:.4f})",
    )

    ax.set_title("Test-Set Precision-Recall Curves", pad=12, fontweight="bold")
    ax.set_xlabel("Recall (Failure Detection Rate)")
    ax.set_ylabel("Precision")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.05)
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.94)

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_cost_vs_threshold(
    y_test: np.ndarray,
    model_outputs: Dict[str, Dict[str, Any]],
    save_path: Path,
) -> None:
    """Plot test-set operational cost ($) vs threshold, marking val-optimal vs default 0.50."""
    thresholds = np.linspace(0.01, 0.99, 99)
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.4), dpi=300, sharey=True)

    panel_specs = [
        ("baseline_bce", "Baseline BCE"),
        ("asymmetric_loss_15x", "Asymmetric Loss (15x)"),
    ]

    max_y = 0.0
    cached_curves: Dict[str, Tuple[List[float], List[float]]] = {}
    for key, _ in panel_specs:
        raw_probs = model_outputs[key]["test_probs_raw"]
        cal_probs = model_outputs[key]["test_probs_cal"]
        raw_costs = [
            compute_operational_cost(y_test, raw_probs, float(t), FN_COST, FP_COST)["total_cost"]
            for t in thresholds
        ]
        cal_costs = [
            compute_operational_cost(y_test, cal_probs, float(t), FN_COST, FP_COST)["total_cost"]
            for t in thresholds
        ]
        cached_curves[key] = (raw_costs, cal_costs)
        max_y = max(max_y, max(raw_costs), max(cal_costs))

    for ax, (key, title) in zip(axes, panel_specs):
        out = model_outputs[key]
        raw_costs, cal_costs = cached_curves[key]
        opt_thresh = out["val_optimal_threshold"]
        cal_opt_cost = out["cal_metrics"]["total_operational_cost"]
        raw_default_cost = out["raw_metrics"]["total_operational_cost"]

        ax.plot(
            thresholds,
            raw_costs,
            linestyle="--",
            linewidth=1.8,
            color="#D95F02",
            alpha=0.85,
            label="Uncalibrated test cost curve",
        )
        ax.plot(
            thresholds,
            cal_costs,
            linestyle="-",
            linewidth=2.2,
            color="#1B9E77",
            label="Temperature-Scaled test cost curve",
        )

        ax.axvline(0.50, color="#D95F02", linestyle=":", linewidth=1.3, alpha=0.8)
        ax.scatter(
            [0.50],
            [raw_default_cost],
            color="#D95F02",
            edgecolor="black",
            s=75,
            zorder=5,
            label=f"Uncalibrated @ t=0.50 (${raw_default_cost:,.0f})",
        )

        ax.axvline(opt_thresh, color="#1B9E77", linestyle="-.", linewidth=1.4, alpha=0.9)
        ax.scatter(
            [opt_thresh],
            [cal_opt_cost],
            color="#1B9E77",
            edgecolor="black",
            marker="*",
            s=170,
            zorder=6,
            label=f"Calibrated @ val-opt t={opt_thresh:.2f} (${cal_opt_cost:,.0f})",
        )

        ax.set_title(title, pad=10, fontweight="bold")
        ax.set_xlabel("Decision Threshold")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, max_y * 1.12)
        ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("${x:,.0f}"))
        ax.grid(True, linestyle=":", alpha=0.55)
        ax.legend(loc="upper center", frameon=True, facecolor="white", framealpha=0.94, fontsize=8.8)

    axes[0].set_ylabel("Holdout Test Operational Cost ($)")
    fig.suptitle(
        r"Operational Cost vs. Decision Threshold on Holdout Test Set (FN = \$1,500, FP = \$100)",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    set_seed(DEFAULT_SEED)
    device = torch.device("cpu")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MLRUNS_DIR.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(MLRUNS_DIR.resolve().as_uri())
    mlflow.set_experiment(EXPERIMENT_NAME)

    bundle = load_and_preprocess_data(csv_path=DEFAULT_DATA_PATH, seed=DEFAULT_SEED)
    y_val_tensor = torch.tensor(bundle.y_val, dtype=torch.float32)

    checkpoint_specs = [
        ("baseline_bce", "Baseline BCE", CHECKPOINT_DIR / "baseline_bce_best.pt"),
        ("asymmetric_loss_15x", "Asymmetric Loss 15x", CHECKPOINT_DIR / "asymmetric_loss_15x_best.pt"),
    ]

    model_outputs: Dict[str, Dict[str, Any]] = {}
    variants_summary: List[Dict[str, Any]] = []

    for key, display_name, ckpt_path in checkpoint_specs:
        model, ckpt = load_checkpoint_model(ckpt_path, device=device)

        val_logits = predict_logits(model, bundle.X_val, device=device)
        test_logits = predict_logits(model, bundle.X_test, device=device)

        test_probs_raw = torch.sigmoid(test_logits).numpy().reshape(-1)
        raw_metrics = evaluate_predictions(bundle.y_test, test_probs_raw, threshold=0.50)

        # Fit TemperatureScaler strictly on validation logits
        scaler = TemperatureScaler(init_temperature=1.0)
        learned_temp = scaler.fit(val_logits, y_val_tensor)

        val_probs_cal = scaler.predict_proba(val_logits)
        test_probs_cal = scaler.predict_proba(test_logits)

        # Optimize threshold strictly on validation calibrated probabilities
        val_opt_thresh, val_opt_cost, _ = find_optimal_threshold(
            y_true=bundle.y_val,
            y_prob=val_probs_cal,
            fn_cost=FN_COST,
            fp_cost=FP_COST,
        )

        cal_metrics = evaluate_predictions(bundle.y_test, test_probs_cal, threshold=val_opt_thresh)

        model_outputs[key] = {
            "display_name": display_name,
            "checkpoint": str(ckpt_path.name),
            "mlflow_run_id": ckpt.get("mlflow_run_id"),
            "best_epoch": int(ckpt.get("best_epoch", 0)),
            "best_val_pr_auc": float(ckpt.get("best_val_pr_auc", 0.0)),
            "temperature": float(learned_temp),
            "val_optimal_threshold": float(val_opt_thresh),
            "val_optimal_cost": float(val_opt_cost),
            "test_probs_raw": test_probs_raw,
            "test_probs_cal": test_probs_cal,
            "raw_metrics": raw_metrics,
            "cal_metrics": cal_metrics,
        }

        variants_summary.append(
            {
                "variant_id": f"{key}_uncalibrated_t050",
                "model": display_name,
                "calibration": "Uncalibrated",
                "threshold_policy": "Default (0.50)",
                "temperature": 1.0,
                **raw_metrics,
            }
        )
        variants_summary.append(
            {
                "variant_id": f"{key}_calibrated_opt",
                "model": display_name,
                "calibration": "Temperature Scaled",
                "threshold_policy": f"Val-Optimal ({val_opt_thresh:.2f})",
                "temperature": float(learned_temp),
                **cal_metrics,
            }
        )

    # Generate publication-quality figures (300 DPI)
    reliability_path = FIGURES_DIR / "reliability_diagram.png"
    pr_curve_path = FIGURES_DIR / "pr_curve.png"
    cost_curve_path = FIGURES_DIR / "cost_vs_threshold.png"

    plot_reliability_diagram(bundle.y_test, model_outputs, reliability_path)
    plot_pr_curve(bundle.y_test, model_outputs, pr_curve_path)
    plot_cost_vs_threshold(bundle.y_test, model_outputs, cost_curve_path)

    # Save JSON summary
    summary_payload = {
        "cost_structure": {"fn_cost_usd": FN_COST, "fp_cost_usd": FP_COST},
        "dataset_splits": bundle.split_stats,
        "feature_names": bundle.feature_names,
        "models": {
            key: {
                "display_name": out["display_name"],
                "checkpoint": out["checkpoint"],
                "mlflow_run_id": out["mlflow_run_id"],
                "best_epoch": out["best_epoch"],
                "best_val_pr_auc": out["best_val_pr_auc"],
                "learned_temperature": out["temperature"],
                "val_optimal_threshold": out["val_optimal_threshold"],
                "val_optimal_cost": out["val_optimal_cost"],
                "test_uncalibrated_t050": out["raw_metrics"],
                "test_calibrated_val_opt": out["cal_metrics"],
            }
            for key, out in model_outputs.items()
        },
        "variants": variants_summary,
    }

    summary_path = REPORTS_DIR / "metrics_summary.json"
    with summary_path.open("w", encoding="utf-8") as fp:
        json.dump(summary_payload, fp, indent=2)

    # Log test metrics back to original MLflow training runs if available
    client = mlflow.tracking.MlflowClient()
    for key, out in model_outputs.items():
        run_id = out["mlflow_run_id"]
        if not run_id:
            continue
        try:
            client.get_run(run_id)
            with mlflow.start_run(run_id=run_id):
                mlflow.log_metrics(
                    {
                        "learned_temperature": out["temperature"],
                        "val_optimal_threshold": out["val_optimal_threshold"],
                        "val_optimal_cost": out["val_optimal_cost"],
                        "test_raw_pr_auc": out["raw_metrics"]["pr_auc"],
                        "test_raw_roc_auc": out["raw_metrics"]["roc_auc"],
                        "test_raw_brier": out["raw_metrics"]["brier_score"],
                        "test_raw_ece": out["raw_metrics"]["ece"],
                        "test_raw_fn": float(out["raw_metrics"]["false_negatives"]),
                        "test_raw_fp": float(out["raw_metrics"]["false_positives"]),
                        "test_raw_cost": out["raw_metrics"]["total_operational_cost"],
                        "test_cal_pr_auc": out["cal_metrics"]["pr_auc"],
                        "test_cal_roc_auc": out["cal_metrics"]["roc_auc"],
                        "test_cal_brier": out["cal_metrics"]["brier_score"],
                        "test_cal_ece": out["cal_metrics"]["ece"],
                        "test_cal_fn": float(out["cal_metrics"]["false_negatives"]),
                        "test_cal_fp": float(out["cal_metrics"]["false_positives"]),
                        "test_cal_cost": out["cal_metrics"]["total_operational_cost"],
                    }
                )
        except Exception as exc:
            print(f"Warning: could not attach test metrics to run {run_id}: {exc}")

    # Also log a dedicated evaluation summary run with all metrics, JSON summary, and figures
    with mlflow.start_run(run_name="evaluation_summary"):
        for variant in variants_summary:
            prefix = variant["variant_id"]
            mlflow.log_metrics(
                {
                    f"{prefix}_pr_auc": variant["pr_auc"],
                    f"{prefix}_roc_auc": variant["roc_auc"],
                    f"{prefix}_brier": variant["brier_score"],
                    f"{prefix}_ece": variant["ece"],
                    f"{prefix}_fn": float(variant["false_negatives"]),
                    f"{prefix}_fp": float(variant["false_positives"]),
                    f"{prefix}_cost": variant["total_operational_cost"],
                    f"{prefix}_threshold": variant["threshold"],
                }
            )
        mlflow.log_artifact(str(summary_path), artifact_path="reports")
        mlflow.log_artifact(str(reliability_path), artifact_path="figures")
        mlflow.log_artifact(str(pr_curve_path), artifact_path="figures")
        mlflow.log_artifact(str(cost_curve_path), artifact_path="figures")

    # Print formatted results summary table
    header = (
        f"{'Variant':<44} | {'Thr':>5} | {'PR-AUC':>7} | {'ROC-AUC':>7} | "
        f"{'Brier':>7} | {'ECE':>7} | {'FN':>3} | {'FP':>3} | {'Cost ($)':>9}"
    )
    print("\n=== Holdout Test Evaluation Summary ===")
    print(header)
    print("-" * len(header))
    for v in variants_summary:
        label = f"{v['model']} ({v['calibration']}, {v['threshold_policy']})"
        print(
            f"{label:<44} | {v['threshold']:>5.2f} | {v['pr_auc']:>7.4f} | {v['roc_auc']:>7.4f} | "
            f"{v['brier_score']:>7.4f} | {v['ece']:>7.4f} | {v['false_negatives']:>3d} | "
            f"{v['false_positives']:>3d} | ${v['total_operational_cost']:>8,.0f}"
        )

    print(f"\nSaved JSON summary to: {summary_path}")
    print(f"Saved figures to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
