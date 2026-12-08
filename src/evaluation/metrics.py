"""Predictive, calibration, clinical (border localisation) and paired-stat metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


# ---------------------------------------------------------------------------
# Predictive + calibration
# ---------------------------------------------------------------------------
def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """10-bin ECE of the positive-class (SNr) probability."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, bins[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def classification_metrics(
    y: np.ndarray, pred: np.ndarray, score: np.ndarray, proba: np.ndarray | None = None
) -> dict:
    """``score`` = any monotone SNr score (ranking metrics); ``proba`` calibrated."""
    y = np.asarray(y)
    out = {
        "macro_f1": f1_score(y, pred, average="macro"),
        "bal_acc": balanced_accuracy_score(y, pred),
        "roc_auc": roc_auc_score(y, score) if len(np.unique(y)) > 1 else np.nan,
        "pr_auc": average_precision_score(y, score) if len(np.unique(y)) > 1 else np.nan,
        "snr_recall": recall_score(y, pred, pos_label=1, zero_division=0),
        "snr_precision": precision_score(y, pred, pos_label=1, zero_division=0),
    }
    p = score if proba is None else proba
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    out["brier"] = brier_score_loss(y, p)
    out["nll"] = log_loss(y, p, labels=[0, 1])
    out["ece"] = expected_calibration_error(y, p)
    return {k: float(v) for k, v in out.items()}


# ---------------------------------------------------------------------------
# Trajectory border localisation (clinical metric)
# ---------------------------------------------------------------------------
def estimate_border(depths: np.ndarray, p_snr: np.ndarray) -> float:
    """Depth (um) of the STN->SNr transition maximising trajectory likelihood.

    Candidate borders are the mid-points between consecutive sorted depths plus
    one step beyond both ends; recordings dorsal to the border are STN, ventral
    ones SNr.
    """
    o = np.argsort(depths)
    d, p = np.asarray(depths)[o], np.clip(np.asarray(p_snr)[o], 1e-4, 1 - 1e-4)
    ll_stn, ll_snr = np.log(1 - p), np.log(p)
    best, best_b = -np.inf, None
    mids = np.concatenate([[d[0] - 500.0], 0.5 * (d[:-1] + d[1:]), [d[-1] + 500.0]])
    for k, b in enumerate(mids):
        ll = ll_stn[:k].sum() + ll_snr[k:].sum()
        if ll > best:
            best, best_b = ll, b
    return float(best_b)


def trajectory_border_errors(
    meta_te: pd.DataFrame, p_snr: np.ndarray, border_table: pd.DataFrame
) -> pd.DataFrame:
    """Per-trajectory absolute error (mm) on the ordered STN+SNr trajectories."""
    df = meta_te[["traj_id", "depth"]].copy()
    df["p"] = np.asarray(p_snr)
    bt = border_table.set_index("traj_id")
    rows = []
    for tid, g in df.groupby("traj_id"):
        if tid not in bt.index or len(g) < 2:
            continue
        est = estimate_border(g["depth"].to_numpy(), g["p"].to_numpy())
        true = bt.loc[tid, "border"]
        rows.append({"traj_id": tid, "est_border": est, "true_border": float(true),
                     "abs_err_mm": abs(est - true) / 1000.0, "n_rec": len(g)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Paired statistics (matched outer folds / seeds)
# ---------------------------------------------------------------------------
def bootstrap_ci(x: np.ndarray, n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_comparison(a: np.ndarray, b: np.ndarray, n_boot: int = 10_000) -> dict:
    """Quantum(a) minus classical(b) paired gap statistics."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    sd = d.std(ddof=1) if len(d) > 1 else np.nan
    try:
        w = stats.wilcoxon(d, alternative="two-sided", zero_method="wilcox")
        p_w = float(w.pvalue)
    except ValueError:  # all differences zero
        p_w = 1.0
    lo, hi = bootstrap_ci(d, n_boot)
    return {
        "n_pairs": len(d),
        "mean_gap": float(d.mean()),
        "median_gap": float(np.median(d)),
        "ci95_lo": lo,
        "ci95_hi": hi,
        "cohen_d": float(d.mean() / sd) if sd and sd > 0 else np.nan,
        "wilcoxon_p": p_w,
        "frac_a_better": float(np.mean(d > 0)),
    }


def holm_adjust(pvals: list[float]) -> list[float]:
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()
