"""Leakage-free chronological data pipeline for the UCI AI4I 2020 dataset."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

DEFAULT_SEED = 42
DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "ai4i2020.csv"

IDENTIFIER_COLS = ["UDI", "Product ID"]
LEAKAGE_COLS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
TARGET_COL = "Machine failure"
CATEGORICAL_COL = "Type"
TYPE_CATEGORIES = ["L", "M", "H"]

BASE_NUMERIC_COLS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
ENGINEERED_NUMERIC_COLS = ["temp_diff", "power_proxy"]
NUMERIC_COLS = BASE_NUMERIC_COLS + ENGINEERED_NUMERIC_COLS


def set_seed(seed: int = DEFAULT_SEED) -> None:
    """Set fixed random seeds across Python, NumPy, and PyTorch for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    torch.use_deterministic_algorithms(False)


@dataclass
class DatasetBundle:
    """Container for scaled train/val/test arrays and pipeline metadata."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    feature_names: List[str]
    scaler: StandardScaler
    split_stats: Dict[str, Dict[str, float]]


class TabularDataset(Dataset):
    """Simple PyTorch Dataset wrapping float32 feature and target arrays."""

    def __init__(self, features: np.ndarray, targets: np.ndarray) -> None:
        self.X = torch.tensor(features, dtype=torch.float32)
        self.y = torch.tensor(targets, dtype=torch.float32).reshape(-1, 1)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


def _engineer_and_encode(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Drop identifiers/leakage columns, compute physics features, and one-hot encode Type."""
    y = df[TARGET_COL].astype(np.float32).to_numpy()

    # Explicitly drop identifiers, sub-failure target leakage indicators, and target
    drop_cols = IDENTIFIER_COLS + LEAKAGE_COLS + [TARGET_COL]
    feature_df = df.drop(columns=drop_cols).copy()

    # Physics-informed domain features
    feature_df["temp_diff"] = (
        feature_df["Process temperature [K]"] - feature_df["Air temperature [K]"]
    )
    feature_df["power_proxy"] = (
        feature_df["Torque [Nm]"] * feature_df["Rotational speed [rpm]"]
    )

    numeric_df = feature_df[NUMERIC_COLS].astype(np.float64)

    # Deterministic one-hot encoding for Type in fixed order (L, M, H)
    ohe_data = {
        f"Type_{cat}": (feature_df[CATEGORICAL_COL] == cat).astype(np.float32).to_numpy()
        for cat in TYPE_CATEGORIES
    }
    ohe_df = pd.DataFrame(ohe_data, index=feature_df.index)

    return numeric_df, ohe_df, y


def load_and_preprocess_data(
    csv_path: Path | str = DEFAULT_DATA_PATH,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = DEFAULT_SEED,
) -> DatasetBundle:
    """Load AI4I 2020 CSV, split chronologically, engineer features, and scale train-only."""
    set_seed(seed)

    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at {csv_path}")

    # UCI AI4I 2020 CSV contains a UTF-8 BOM; utf-8-sig strips it cleanly
    df = pd.read_csv(csv_path, encoding="utf-8-sig")

    expected_cols = set(IDENTIFIER_COLS + LEAKAGE_COLS + [TARGET_COL, CATEGORICAL_COL] + BASE_NUMERIC_COLS)
    missing = expected_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns in dataset: {sorted(missing)}")

    # Strict chronological sort by UDI (no random shuffling across time)
    df = df.sort_values(by="UDI", ascending=True).reset_index(drop=True)

    n_total = len(df)
    train_end = int(round(n_total * train_frac))
    val_end = int(round(n_total * (train_frac + val_frac)))

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    # Verify strict temporal ordering across splits
    assert train_df["UDI"].max() < val_df["UDI"].min(), "Chronological overlap between train and val!"
    assert val_df["UDI"].max() < test_df["UDI"].min(), "Chronological overlap between val and test!"

    train_num, train_ohe, y_train = _engineer_and_encode(train_df)
    val_num, val_ohe, y_val = _engineer_and_encode(val_df)
    test_num, test_ohe, y_test = _engineer_and_encode(test_df)

    # Fit StandardScaler strictly on training numeric features
    scaler = StandardScaler()
    X_train_num = scaler.fit_transform(train_num.to_numpy()).astype(np.float32)
    X_val_num = scaler.transform(val_num.to_numpy()).astype(np.float32)
    X_test_num = scaler.transform(test_num.to_numpy()).astype(np.float32)

    X_train = np.hstack([X_train_num, train_ohe.to_numpy(dtype=np.float32)])
    X_val = np.hstack([X_val_num, val_ohe.to_numpy(dtype=np.float32)])
    X_test = np.hstack([X_test_num, test_ohe.to_numpy(dtype=np.float32)])

    feature_names = NUMERIC_COLS + list(train_ohe.columns)

    # Guardrail check: ensure no leakage or identifier column survived into feature_names
    forbidden = set(IDENTIFIER_COLS + LEAKAGE_COLS + [TARGET_COL])
    assert forbidden.isdisjoint(set(feature_names)), "Forbidden column leaked into features!"

    split_stats = {
        "train": {
            "n_samples": int(len(y_train)),
            "n_positives": int(y_train.sum()),
            "positive_rate": float(y_train.mean()),
            "udi_min": int(train_df["UDI"].min()),
            "udi_max": int(train_df["UDI"].max()),
        },
        "val": {
            "n_samples": int(len(y_val)),
            "n_positives": int(y_val.sum()),
            "positive_rate": float(y_val.mean()),
            "udi_min": int(val_df["UDI"].min()),
            "udi_max": int(val_df["UDI"].max()),
        },
        "test": {
            "n_samples": int(len(y_test)),
            "n_positives": int(y_test.sum()),
            "positive_rate": float(y_test.mean()),
            "udi_min": int(test_df["UDI"].min()),
            "udi_max": int(test_df["UDI"].max()),
        },
    }

    return DatasetBundle(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        feature_names=feature_names,
        scaler=scaler,
        split_stats=split_stats,
    )


def create_dataloaders(
    bundle: DatasetBundle,
    batch_size: int = 128,
    seed: int = DEFAULT_SEED,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create reproducible PyTorch DataLoaders (shuffling training batches only)."""
    train_generator = torch.Generator()
    train_generator.manual_seed(seed)

    train_loader = DataLoader(
        TabularDataset(bundle.X_train, bundle.y_train),
        batch_size=batch_size,
        shuffle=True,
        generator=train_generator,
    )
    val_loader = DataLoader(
        TabularDataset(bundle.X_val, bundle.y_val),
        batch_size=batch_size,
        shuffle=False,
    )
    test_loader = DataLoader(
        TabularDataset(bundle.X_test, bundle.y_test),
        batch_size=batch_size,
        shuffle=False,
    )
    return train_loader, val_loader, test_loader
