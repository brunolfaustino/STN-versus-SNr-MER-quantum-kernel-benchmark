"""Classical comparators and the shared precomputed-kernel SVC wrapper.

Every model sees identical train-only preprocessed features and identical
patient-grouped inner folds. Hyper-parameter selection always maximises inner
macro-F1 (the primary endpoint).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from itertools import product
from typing import Callable, Iterable

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import SVC
from xgboost import XGBClassifier

CLASSICAL_MODELS = ("lr", "lin_svm", "rbf_fixed", "rbf_tuned", "rf", "xgb")

RBF_GRID = {"C": [0.1, 1.0, 10.0, 100.0], "gamma": ["scale", 0.01, 0.05, 0.1, 0.5, 1.0]}
RF_GRID = {"max_depth": [None, 8], "min_samples_leaf": [1, 5]}
XGB_GRID = {"max_depth": [3, 5], "learning_rate": [0.05, 0.1]}


@dataclass
class FitResult:
    pred: np.ndarray
    score: np.ndarray  # monotone SNr score (decision function / probability)
    proba: np.ndarray  # SNr probability (Platt for SVMs)
    fit_time: float = 0.0  # solver fit+predict seconds
    kernel_time: float = 0.0  # kernel evaluation seconds (quantum only)
    params: dict = field(default_factory=dict)


def grid_iter(grid: dict) -> list[dict]:
    keys = list(grid)
    return [dict(zip(keys, v)) for v in product(*[grid[k] for k in keys])]


def inner_folds(y: np.ndarray, groups: np.ndarray, n_splits: int = 3, seed: int = 0):
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(cv.split(np.zeros(len(y)), y, groups))


def select_best(
    candidates: Iterable[dict],
    eval_fn: Callable[[dict, np.ndarray, np.ndarray], float],
    folds: list,
) -> tuple[dict, float]:
    best, best_s = None, -np.inf
    for cand in candidates:
        s = float(np.mean([eval_fn(cand, tr, va) for tr, va in folds]))
        if s > best_s:
            best, best_s = cand, s
    return best, best_s


# ---------------------------------------------------------------------------
# Precomputed-kernel SVC (used by RBF-reference and all quantum kernels)
# ---------------------------------------------------------------------------
def svc_precomputed(Ktr: np.ndarray, ytr: np.ndarray, Kte: np.ndarray, C: float,
                    probability: bool = True) -> FitResult:
    t = time.perf_counter()
    clf = SVC(kernel="precomputed", C=C, class_weight="balanced",
              probability=probability, random_state=0)
    clf.fit(Ktr, ytr)
    pred = clf.predict(Kte)
    score = clf.decision_function(Kte)
    proba = clf.predict_proba(Kte)[:, 1] if probability else 1 / (1 + np.exp(-score))
    return FitResult(pred, score, proba, fit_time=time.perf_counter() - t, params={"C": C})


def svc_inner_f1(K: np.ndarray, y: np.ndarray, C: float, tr: np.ndarray, va: np.ndarray) -> float:
    clf = SVC(kernel="precomputed", C=C, class_weight="balanced")
    clf.fit(K[np.ix_(tr, tr)], y[tr])
    return f1_score(y[va], clf.predict(K[np.ix_(va, tr)]), average="macro")


# ---------------------------------------------------------------------------
# Classical models
# ---------------------------------------------------------------------------
def _fit_svc(Ztr, ytr, Zte, kernel: str, C: float, gamma="scale") -> FitResult:
    t = time.perf_counter()
    clf = SVC(kernel=kernel, C=C, gamma=gamma, class_weight="balanced",
              probability=True, random_state=0)
    clf.fit(Ztr, ytr)
    pred = clf.predict(Zte)
    return FitResult(pred, clf.decision_function(Zte), clf.predict_proba(Zte)[:, 1],
                     fit_time=time.perf_counter() - t, params={"C": C, "gamma": gamma})


def _make_tree(name: str, params: dict, ytr: np.ndarray, seed: int):
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=300, class_weight="balanced", n_jobs=1, random_state=seed, **params
        )
    spw = float((ytr == 0).sum() / max(1, (ytr == 1).sum()))
    return XGBClassifier(
        n_estimators=200, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw,
        tree_method="hist", n_jobs=1, random_state=seed, eval_metric="logloss", **params
    )


def fit_predict_classical(
    name: str, Ztr: np.ndarray, ytr: np.ndarray, gtr: np.ndarray, Zte: np.ndarray,
    seed: int = 0, inner_seed: int = 0,
) -> FitResult:
    """Fit ``name`` on (Ztr, ytr), tuning with patient-grouped inner CV if needed."""
    if name == "lr":
        t = time.perf_counter()
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)
        clf.fit(Ztr, ytr)
        return FitResult(clf.predict(Zte), clf.decision_function(Zte),
                         clf.predict_proba(Zte)[:, 1], time.perf_counter() - t)
    if name == "lin_svm":
        return _fit_svc(Ztr, ytr, Zte, "linear", C=1.0)
    if name == "rbf_fixed":
        return _fit_svc(Ztr, ytr, Zte, "rbf", C=1.0, gamma="scale")

    folds = inner_folds(ytr, gtr, 3, inner_seed)
    if name == "rbf_tuned":
        def ev(p, tr, va):
            clf = SVC(kernel="rbf", C=p["C"], gamma=p["gamma"], class_weight="balanced")
            clf.fit(Ztr[tr], ytr[tr])
            return f1_score(ytr[va], clf.predict(Ztr[va]), average="macro")
        best, _ = select_best(grid_iter(RBF_GRID), ev, folds)
        r = _fit_svc(Ztr, ytr, Zte, "rbf", **best)
        r.params = best
        return r

    if name in ("rf", "xgb"):
        grid = RF_GRID if name == "rf" else XGB_GRID

        def ev(p, tr, va):
            m = _make_tree(name, p, ytr[tr], seed)
            m.fit(Ztr[tr], ytr[tr])
            return f1_score(ytr[va], m.predict(Ztr[va]), average="macro")
        best, _ = select_best(grid_iter(grid), ev, folds)
        t = time.perf_counter()
        m = _make_tree(name, best, ytr, seed)
        m.fit(Ztr, ytr)
        proba = m.predict_proba(Zte)[:, 1]
        return FitResult((proba >= 0.5).astype(int), proba, proba, time.perf_counter() - t, params=best)
    raise ValueError(name)
