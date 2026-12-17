"""Training script with MLflow experiment tracking for predictive maintenance."""

from __future__ import annotations

import copy
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import mlflow
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import (
    DEFAULT_DATA_PATH,
    DEFAULT_SEED,
    DatasetBundle,
    create_dataloaders,
    load_and_preprocess_data,
    set_seed,
)
from src.losses import AsymmetricBCELoss
from src.model import ResidualMLP

EXPERIMENT_NAME = "predictive-maintenance-calibration"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
MLRUNS_DIR = PROJECT_ROOT / "mlruns"


@dataclass
class TrainConfig:
    run_name: str
    loss_type: str
    fn_weight: float = 1.0
    fp_weight: float = 1.0
    hidden_dim: int = 128
    num_blocks: int = 2
    dropout: float = 0.25
    batch_size: int = 256
    lr: float = 5e-4
    weight_decay: float = 1e-3
    max_epochs: int = 120
    patience: int = 25
    grad_clip_norm: float = 1.0
    eta_min: float = 1e-5
    seed: int = DEFAULT_SEED


def _build_loss(config: TrainConfig) -> nn.Module:
    if config.loss_type == "bce":
        return nn.BCEWithLogitsLoss()
    if config.loss_type == "asymmetric_bce":
        return AsymmetricBCELoss(fn_weight=config.fn_weight, fp_weight=config.fp_weight)
    raise ValueError(f"Unknown loss_type: {config.loss_type}")


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    """Compute validation loss, unweighted BCE loss, PR-AUC, and ROC-AUC."""
    model.eval()
    bce_unweighted = nn.BCEWithLogitsLoss()

    total_loss = 0.0
    total_bce = 0.0
    total_samples = 0
    all_logits: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []

    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        bce = bce_unweighted(logits, y_batch)

        bs = X_batch.size(0)
        total_loss += float(loss.item()) * bs
        total_bce += float(bce.item()) * bs
        total_samples += bs

        all_logits.append(logits.cpu().numpy().reshape(-1))
        all_targets.append(y_batch.cpu().numpy().reshape(-1))

    logits_np = np.concatenate(all_logits)
    targets_np = np.concatenate(all_targets)
    probs_np = 1.0 / (1.0 + np.exp(-np.clip(logits_np, -50.0, 50.0)))

    pr_auc = float(average_precision_score(targets_np, probs_np))
    roc_auc = float(roc_auc_score(targets_np, probs_np))

    return {
        "loss": total_loss / max(total_samples, 1),
        "bce_loss": total_bce / max(total_samples, 1),
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
    }


def train_single_experiment(
    config: TrainConfig,
    bundle: DatasetBundle,
    device: torch.device,
) -> Tuple[Path, str, float]:
    """Train one ResidualMLP experiment, log metrics to MLflow, and save best checkpoint."""
    set_seed(config.seed)
    train_loader, val_loader, _ = create_dataloaders(
        bundle=bundle,
        batch_size=config.batch_size,
        seed=config.seed,
    )

    model = ResidualMLP(
        in_features=bundle.X_train.shape[1],
        hidden_dim=config.hidden_dim,
        num_blocks=config.num_blocks,
        dropout=config.dropout,
    ).to(device)

    criterion = _build_loss(config)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config.max_epochs,
        eta_min=config.eta_min,
    )

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_path = CHECKPOINT_DIR / f"{config.run_name}_best.pt"

    best_val_pr_auc = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    best_state_dict = copy.deepcopy(model.state_dict())

    with mlflow.start_run(run_name=config.run_name) as run:
        run_id = run.info.run_id

        params = asdict(config)
        params["in_features"] = int(bundle.X_train.shape[1])
        params["n_train"] = int(len(bundle.y_train))
        params["n_val"] = int(len(bundle.y_val))
        params["n_test"] = int(len(bundle.y_test))
        params["device"] = str(device)
        mlflow.log_params(params)

        print(f"\n=== Training run: {config.run_name} (loss={config.loss_type}) ===")
        for epoch in range(1, config.max_epochs + 1):
            model.train()
            train_loss_sum = 0.0
            train_samples = 0
            grad_norms: List[float] = []

            for X_batch, y_batch in train_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)

                optimizer.zero_grad()
                logits = model(X_batch)
                loss = criterion(logits, y_batch)
                loss.backward()

                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), max_norm=config.grad_clip_norm
                    ).item()
                )
                grad_norms.append(grad_norm)
                optimizer.step()

                bs = X_batch.size(0)
                train_loss_sum += float(loss.item()) * bs
                train_samples += bs

            scheduler.step()

            train_loss = train_loss_sum / max(train_samples, 1)
            mean_grad_norm = float(np.mean(grad_norms))
            max_grad_norm = float(np.max(grad_norms))
            current_lr = float(optimizer.param_groups[0]["lr"])

            val_metrics = evaluate_loader(model, val_loader, criterion, device)

            mlflow.log_metrics(
                {
                    "train_loss": train_loss,
                    "val_loss": val_metrics["loss"],
                    "val_bce_loss": val_metrics["bce_loss"],
                    "val_pr_auc": val_metrics["pr_auc"],
                    "val_roc_auc": val_metrics["roc_auc"],
                    "grad_norm_mean": mean_grad_norm,
                    "grad_norm_max": max_grad_norm,
                    "lr": current_lr,
                },
                step=epoch,
            )

            if val_metrics["pr_auc"] > best_val_pr_auc + 1e-6:
                best_val_pr_auc = val_metrics["pr_auc"]
                best_epoch = epoch
                epochs_without_improvement = 0
                best_state_dict = copy.deepcopy(model.state_dict())
            else:
                epochs_without_improvement += 1

            if epoch == 1 or epoch % 10 == 0 or epochs_without_improvement == 0:
                print(
                    f"Epoch {epoch:03d}/{config.max_epochs} | "
                    f"train_loss={train_loss:.4f} | val_loss={val_metrics['loss']:.4f} | "
                    f"val_pr_auc={val_metrics['pr_auc']:.4f} | grad_norm={mean_grad_norm:.3f}"
                )

            if epochs_without_improvement >= config.patience:
                print(
                    f"Early stopping triggered at epoch {epoch} "
                    f"(best epoch={best_epoch}, best val PR-AUC={best_val_pr_auc:.4f})"
                )
                break

        mlflow.log_metrics(
            {
                "best_val_pr_auc": best_val_pr_auc,
                "best_epoch": float(best_epoch),
            }
        )

        checkpoint_payload = {
            "run_name": config.run_name,
            "loss_type": config.loss_type,
            "fn_weight": config.fn_weight,
            "fp_weight": config.fp_weight,
            "mlflow_run_id": run_id,
            "best_epoch": best_epoch,
            "best_val_pr_auc": best_val_pr_auc,
            "seed": config.seed,
            "feature_names": bundle.feature_names,
            "model_config": {
                "in_features": int(bundle.X_train.shape[1]),
                "hidden_dim": config.hidden_dim,
                "num_blocks": config.num_blocks,
                "dropout": config.dropout,
            },
            "model_state_dict": best_state_dict,
        }
        torch.save(checkpoint_payload, checkpoint_path)
        print(f"Saved best checkpoint to {checkpoint_path} (best_val_pr_auc={best_val_pr_auc:.4f})")

    return checkpoint_path, run_id, best_val_pr_auc


def main() -> None:
    set_seed(DEFAULT_SEED)
    device = torch.device("cpu")

    MLRUNS_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(MLRUNS_DIR.resolve().as_uri())
    mlflow.set_experiment(EXPERIMENT_NAME)

    bundle = load_and_preprocess_data(csv_path=DEFAULT_DATA_PATH, seed=DEFAULT_SEED)
    print("Loaded AI4I 2020 dataset with chronological splits:")
    for split_name, stats in bundle.split_stats.items():
        print(
            f"  {split_name:5s}: n={stats['n_samples']:4d}, "
            f"failures={stats['n_positives']:3d} ({stats['positive_rate']*100:.2f}%), "
            f"UDI=[{stats['udi_min']}, {stats['udi_max']}]"
        )
    print(f"Features ({len(bundle.feature_names)}): {bundle.feature_names}")

    experiments = [
        TrainConfig(
            run_name="baseline_bce",
            loss_type="bce",
            fn_weight=1.0,
            fp_weight=1.0,
        ),
        TrainConfig(
            run_name="asymmetric_loss_15x",
            loss_type="asymmetric_bce",
            fn_weight=15.0,
            fp_weight=1.0,
        ),
    ]

    for cfg in experiments:
        train_single_experiment(config=cfg, bundle=bundle, device=device)

    print("\nTraining complete for all experiments.")


if __name__ == "__main__":
    main()
