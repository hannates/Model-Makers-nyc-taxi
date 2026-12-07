"""
Time-series cross-validation splits for the NYC taxi-demand project (Part 2/3).

Why not ordinary K-fold? Shuffling rows would put, e.g., a Tuesday in August in
training and the Monday before it in validation, so the model would learn from
the future. Instead every fold trains on an expanding window of past months
and validates on the NEXT month only:

    Fold 1: train Jan-Jun 2023 -> validate Jul 2023
    Fold 2: train Jan-Jul 2023 -> validate Aug 2023
    Fold 3: train Jan-Aug 2023 -> validate Sep 2023
    Fold 4: train Jan-Sep 2023 -> validate Oct 2023
    Fold 5: train Jan-Oct 2023 -> validate Nov 2023
    Test:   train Jan-Dec 2023 -> test all of 2024 (touch only once, at the end)

Features are already computed from hours strictly before each row's hour
(see features.py), so no extra gap between train and validation is needed.

Usage:
    from src.cv import time_folds, test_split, iter_folds
    for k, train_idx, val_idx in iter_folds(df):
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        ...

All functions take the feature DataFrame (needs columns date_hour and
valid_target) and return integer row positions, so they work with
df.iloc[...] and with numpy arrays built from df.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TRAIN_START = pd.Timestamp("2023-01-01")


@dataclass(frozen=True)
class Fold:
    k: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp   # exclusive
    val_start: pd.Timestamp
    val_end: pd.Timestamp     # exclusive

    def label(self) -> str:
        return (f"Fold {self.k}: train {self.train_start:%b}-{(self.train_end - pd.Timedelta(hours=1)):%b %Y}"
                f" -> val {self.val_start:%b %Y}")


FOLDS: list[Fold] = [
    Fold(k + 1, TRAIN_START, pd.Timestamp(f"2023-{m:02d}-01"),
         pd.Timestamp(f"2023-{m:02d}-01"), pd.Timestamp(f"2023-{m + 1:02d}-01"))
    for k, m in enumerate(range(7, 12))          # validation months Jul..Nov
]
TEST = Fold(0, TRAIN_START, pd.Timestamp("2024-01-01"),
            pd.Timestamp("2024-01-01"), pd.Timestamp("2025-01-01"))


def _idx(df: pd.DataFrame, start, end, valid_only: bool) -> np.ndarray:
    t = df["date_hour"]
    mask = (t >= start) & (t < end)
    if valid_only and "valid_target" in df:
        mask &= df["valid_target"].astype(bool)
    return np.flatnonzero(mask.to_numpy())


def time_folds(df: pd.DataFrame, valid_only: bool = True) -> list[tuple[np.ndarray, np.ndarray]]:
    """List of (train_idx, val_idx) for the 5 expanding-window folds.
    valid_only drops the non-existent spring-forward DST hours from both sides."""
    return [(_idx(df, f.train_start, f.train_end, valid_only),
             _idx(df, f.val_start, f.val_end, valid_only)) for f in FOLDS]


def iter_folds(df: pd.DataFrame, valid_only: bool = True):
    """Yields (fold_number, train_idx, val_idx)."""
    for f, (tr, va) in zip(FOLDS, time_folds(df, valid_only)):
        yield f.k, tr, va


def test_split(df: pd.DataFrame, valid_only: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """(train_idx, test_idx): train on all of 2023, test on all of 2024."""
    return (_idx(df, TEST.train_start, TEST.train_end, valid_only),
            _idx(df, TEST.val_start, TEST.val_end, valid_only))


def describe(df: pd.DataFrame) -> pd.DataFrame:
    """Small table of fold date ranges and row counts (handy for the report)."""
    rows = []
    for f, (tr, va) in zip(FOLDS + [TEST], time_folds(df) + [test_split(df)]):
        rows.append({
            "fold": "Test" if f.k == 0 else f.k,
            "train": f"{df['date_hour'].iloc[tr].min():%Y-%m-%d} to {df['date_hour'].iloc[tr].max():%Y-%m-%d}",
            "validate/test": f"{df['date_hour'].iloc[va].min():%Y-%m-%d} to {df['date_hour'].iloc[va].max():%Y-%m-%d}",
            "train_rows": len(tr),
            "val_rows": len(va),
        })
    return pd.DataFrame(rows)
