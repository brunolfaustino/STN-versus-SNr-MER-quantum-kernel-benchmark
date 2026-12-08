"""Patient-grouped, leakage-free splitting utilities.

All splits group by ``patient`` (up to 3 electrodes are recorded simultaneously
and both hemispheres belong to the same patient), so no patient ever appears on
both sides of a train / validation / test boundary.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SEEDS = (7, 42, 123)
LOW_DATA_BUDGETS = (10, 20, 40, None)  # None = full training cohort


@dataclass
class OuterSplit:
    seed: int
    fold: int
    train_idx: np.ndarray
    test_idx: np.ndarray


def _group_strat_labels(df: pd.DataFrame) -> np.ndarray:
    return df["label"].to_numpy()


def outer_splits(
    df: pd.DataFrame, n_splits: int = 5, seeds=SEEDS
) -> list[OuterSplit]:
    """5-fold StratifiedGroupKFold by patient, repeated with different seeds."""
    y = _group_strat_labels(df)
    g = df["patient"].to_numpy()
    out = []
    for seed in seeds:
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for k, (tr, te) in enumerate(cv.split(np.zeros(len(df)), y, g)):
            out.append(OuterSplit(seed, k, tr, te))
    return out


def inner_splits(
    df: pd.DataFrame, train_idx: np.ndarray, n_splits: int = 3, seed: int = 0
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """3-fold StratifiedGroupKFold by patient *inside* an outer training set.

    Yields index arrays relative to ``df`` (not to ``train_idx``).
    """
    sub = df.iloc[train_idx]
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, va in cv.split(np.zeros(len(sub)), sub["label"].to_numpy(), sub["patient"].to_numpy()):
        yield train_idx[tr], train_idx[va]


def subsample_patients(
    df: pd.DataFrame, train_idx: np.ndarray, n_patients: int | None, seed: int
) -> np.ndarray:
    """Subsample the training cohort to ``n_patients`` patients.

    Stratified by SNr presence: the share of patients that have >= 1 SNr
    recording is preserved, so small cohorts always contain both classes.
    ``None`` returns the full training set.
    """
    if n_patients is None:
        return train_idx
    sub = df.iloc[train_idx]
    has_snr = sub.groupby("patient")["label"].max()
    pats = has_snr.index.to_numpy()
    if n_patients >= len(pats):
        return train_idx
    rng = np.random.default_rng(seed)
    pos = pats[has_snr.to_numpy() == 1]
    neg = pats[has_snr.to_numpy() == 0]
    n_pos = int(round(n_patients * len(pos) / len(pats)))
    n_pos = min(max(n_pos, 2), len(pos), n_patients)
    n_neg = min(n_patients - n_pos, len(neg))
    n_pos = min(n_patients - n_neg, len(pos))
    chosen = np.concatenate([
        rng.choice(pos, n_pos, replace=False),
        rng.choice(neg, n_neg, replace=False) if n_neg > 0 else np.array([], dtype=pats.dtype),
    ])
    mask = sub["patient"].isin(chosen).to_numpy()
    return train_idx[mask]


def assert_no_patient_overlap(df: pd.DataFrame, a: np.ndarray, b: np.ndarray) -> None:
    pa = set(df.iloc[a]["patient"].unique())
    pb = set(df.iloc[b]["patient"].unique())
    inter = pa & pb
    if inter:
        raise AssertionError(f"patient leakage between splits: {sorted(inter)[:5]}")
