"""Quantum-kernel SVMs with patient-grouped nested hyper-parameter selection.

Identical solver, class weighting and inner folds as the classical RBF-SVM:
only the Gram matrix differs.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src.kernels.qiskit_kernels import QuantumKernelBank, gram_diagnostics
from src.models.baselines import (
    FitResult, grid_iter, inner_folds, select_best, svc_inner_f1, svc_precomputed,
)

# Plan grids are BW alpha {0.1,0.25,0.5,1.0}, PQK alpha {0.25,0.5,1,2}, gamma {0.1,0.5,1,2}.
# A first pilot split selected the lowest alpha in *every* inner CV (grid-boundary hit), so
# the grids are extended downwards (supersets of the plan grids) to avoid handicapping the
# quantum kernels relative to the RBF-SVM, whose gamma grid spans two decades.
BW_ALPHAS = [0.02, 0.05, 0.1, 0.25, 0.5, 1.0]
BW_C = [0.1, 1.0, 10.0]
PQK_ALPHAS = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0]
PQK_GAMMAS = [0.1, 0.5, 1.0, 2.0, 5.0]
QUANTUM_MODELS = ("fqk_zz_fixed", "fqk_pauli_fixed", "fqk_zz_bw", "fqk_pauli_bw", "pqk")


def _timed(fn, *a, **k):
    t = time.perf_counter()
    out = fn(*a, **k)
    return out, time.perf_counter() - t


def run_quantum_models(
    Utr: np.ndarray, Ute: np.ndarray, ytr: np.ndarray, gtr: np.ndarray,
    models=QUANTUM_MODELS, backend: str = "fast", reps: int = 2,
    inner_seed: int = 0, diag_n: int = 600, diag_seed: int = 0, paulis=None,
) -> tuple[dict[str, FitResult], list[dict]]:
    """Return {model: FitResult} on the test rows and kernel-geometry diagnostics.

    ``Utr``/``Ute`` are train-only min-max features in [-1, 1].
    """
    ntr = len(Utr)
    bank = QuantumKernelBank(np.vstack([Utr, Ute]), reps=reps, backend=backend, paulis=paulis)
    folds = inner_folds(ytr, gtr, 3, inner_seed)
    results: dict[str, FitResult] = {}
    state_t = lambda fam, a: bank._state_time.get((fam, float(a)), 0.0)  # noqa: E731

    def finish(K, C):
        r = svc_precomputed(K[:ntr, :ntr], ytr, K[ntr:, :ntr], C)
        return r

    for fam in ("zz", "pauli"):
        # ---- fixed: alpha = 1 (angles in [-pi, pi]), C = 1 -------------------
        name = f"fqk_{fam}_fixed"
        if name in models:
            bank.psi(fam, 1.0)
            K, tk = _timed(bank.fqk, fam, 1.0)
            r = finish(K, 1.0)
            r.kernel_time = tk + state_t(fam, 1.0)
            r.params = {"alpha": 1.0, "C": 1.0}
            results[name] = r
        # ---- bandwidth-tuned ------------------------------------------------
        name = f"fqk_{fam}_bw"
        if name in models:
            kt = 0.0
            Ks = {}
            for a in BW_ALPHAS:
                bank.psi(fam, a)
                Ks[a], tk = _timed(bank.fqk, fam, a)
                kt += tk + state_t(fam, a)
            cands = grid_iter({"alpha": BW_ALPHAS, "C": BW_C})
            ev = lambda p, tr, va: svc_inner_f1(Ks[p["alpha"]][:ntr, :ntr], ytr, p["C"], tr, va)  # noqa: E731
            best, _ = select_best(cands, ev, folds)
            r = finish(Ks[best["alpha"]], best["C"])
            r.kernel_time, r.params = kt, best
            results[name] = r

    if "pqk" in models:
        kt = 0.0
        Ks = {}
        for a in PQK_ALPHAS:
            bank.bloch("zz", a)
            for gm in PQK_GAMMAS:
                Ks[(a, gm)], tk = _timed(bank.pqk, "zz", a, gm)
                kt += tk
            kt += state_t("zz", a)
        cands = grid_iter({"alpha": PQK_ALPHAS, "gamma": PQK_GAMMAS, "C": BW_C})
        ev = lambda p, tr, va: svc_inner_f1(  # noqa: E731
            Ks[(p["alpha"], p["gamma"])][:ntr, :ntr], ytr, p["C"], tr, va)
        best, _ = select_best(cands, ev, folds)
        r = finish(Ks[(best["alpha"], best["gamma"])], best["C"])
        r.kernel_time, r.params = kt, best
        results["pqk"] = r

    # ---- kernel geometry on a stratified subsample of the training rows -----
    diag = []
    rng = np.random.default_rng(diag_seed)
    sub = rng.choice(ntr, size=min(diag_n, ntr), replace=False)
    ysub = ytr[sub]
    if len(np.unique(ysub)) > 1:
        for fam in ("zz", "pauli"):
            for a in BW_ALPHAS:
                K = bank.fqk(fam, a)[:ntr, :ntr][np.ix_(sub, sub)]
                diag.append({"kernel": f"fqk_{fam}", "alpha": a, "gamma": np.nan,
                             **gram_diagnostics(K, ysub)})
        for a in PQK_ALPHAS:
            for gm in PQK_GAMMAS:
                K = bank.pqk("zz", a, gm)[:ntr, :ntr][np.ix_(sub, sub)]
                diag.append({"kernel": "pqk", "alpha": a, "gamma": gm,
                             **gram_diagnostics(K, ysub)})
    return results, diag


def rbf_diagnostics(Ztr: np.ndarray, ytr: np.ndarray, n: int = 600, seed: int = 0) -> dict:
    """Gram geometry of the fixed-default RBF kernel (gamma='scale') for reference."""
    rng = np.random.default_rng(seed)
    sub = rng.choice(len(Ztr), size=min(n, len(Ztr)), replace=False)
    Z = Ztr[sub]
    gamma = 1.0 / (Z.shape[1] * Z.var())
    d = (Z**2).sum(1)[:, None] + (Z**2).sum(1)[None, :] - 2 * Z @ Z.T
    K = np.exp(-gamma * np.maximum(d, 0))
    return {"kernel": "rbf_scale", "alpha": np.nan, "gamma": float(gamma),
            **gram_diagnostics(K, ytr[sub])}
