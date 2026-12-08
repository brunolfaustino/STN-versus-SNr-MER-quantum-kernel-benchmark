"""E1 extensions: hybrid kernels, quantum kernel alignment, matched-classical control.

See ``doc/experiment_log.md`` (entry E1) for why these exist and what was fixed
before the results were seen. Everything here is train-only: alignment
objectives, bandwidths and kernel weights are computed on training rows and
inner validation folds, never on the outer test set.

Strategy 1  hybrid kernel     K = lam * K_quantum + (1 - lam) * K_RBF
Strategy 2  QKA               trainable ZZ feature map, centred-KTA objective
Strategy 6  matched-classical: the ZZ fidelity kernel itself, evaluated classically
"""
from __future__ import annotations

import time

import numpy as np

from src.kernels.qiskit_kernels import DEFAULT_PAULIS, PI, QISKIT_ALPHA, linear_blocks, phi_S
from src.models.baselines import FitResult, grid_iter, inner_folds, select_best, svc_inner_f1, svc_precomputed

# --- pre-registered grids (see experiment log E1) ---------------------------
HYBRID_LAMBDAS = [0.0, 0.25, 0.5, 0.75, 1.0]
HYBRID_GAMMAS = ["scale", 0.1, 1.0]
HYBRID_ALPHAS = [0.05, 0.1, 0.25, 0.5]  # subset of the E0 bandwidth grid
C_GRID = [0.1, 1.0, 10.0]
QKA_ALPHAS = [0.05, 0.1, 0.25, 0.5]
QKA_ITERS = 40
QKA_BATCH = 256
EXTENSION_MODELS = ("hybrid_zz", "hybrid_pauli", "qka_zz", "matched_zz")


# ---------------------------------------------------------------------------
# RBF Gram matrix (gamma="scale" matches scikit-learn on the same matrix)
# ---------------------------------------------------------------------------
def rbf_gamma(Z: np.ndarray, gamma) -> float:
    if gamma == "scale":
        return 1.0 / (Z.shape[1] * Z.var())
    return float(gamma)


def rbf_gram(ZA: np.ndarray, ZB: np.ndarray | None, gamma: float) -> np.ndarray:
    ZB = ZA if ZB is None else ZB
    d = (ZA**2).sum(1)[:, None] + (ZB**2).sum(1)[None, :] - 2.0 * ZA @ ZB.T
    return np.exp(-gamma * np.maximum(d, 0.0))


# ---------------------------------------------------------------------------
# Strategy 6: classical kernel with the ZZ feature map's Fourier spectrum
# ---------------------------------------------------------------------------
def zz_phases(X: np.ndarray, alpha: float) -> np.ndarray:
    """Phase of every Z and ZZ term, shape (rows, n + n - 1).

    These are the frequencies the ZZ feature map can represent. The Hadamard
    layers conjugate part of the circuit, so the fidelity kernel is not the cosine
    product over these phases (checked and rejected; see the experiment log), but
    they are still the right classical feature set to match the circuit's capacity.
    """
    A = alpha * PI * np.asarray(X, dtype=float)
    n = A.shape[1]
    cols = [QISKIT_ALPHA * phi_S(A, qs) for qs in linear_blocks(n, 1)]
    cols += [QISKIT_ALPHA * phi_S(A, qs) for qs in linear_blocks(n, 2)]
    return np.column_stack(cols)


def fourier_features(phases: np.ndarray) -> np.ndarray:
    """cos and sin of each phase: the feature space of a cosine kernel on them."""
    return np.column_stack([np.cos(phases), np.sin(phases)])


def fourier_gram(FA: np.ndarray, FB: np.ndarray | None = None) -> np.ndarray:
    """Cosine similarity in the Fourier feature space. PSD, unit diagonal."""
    FB = FA if FB is None else FB
    NA = np.linalg.norm(FA, axis=1)
    NB = np.linalg.norm(FB, axis=1)
    return (FA @ FB.T) / (NA[:, None] * NB[None, :] + 1e-12)


# ---------------------------------------------------------------------------
# Strategy 2: quantum kernel alignment (trainable ZZ feature map)
# ---------------------------------------------------------------------------
def qka_states(X: np.ndarray, scales: np.ndarray, weights: np.ndarray, batch: int = 512) -> np.ndarray:
    """ZZ feature map with per-feature input scales ``s`` and per-term weights ``w``.

    ``weights`` has length n + (n - 1): the n single-qubit Z terms first, then the
    n - 1 linear-entanglement ZZ terms. Setting s = alpha and w = 1 reproduces the
    bandwidth-scaled FQK-ZZ, which the tests check.
    """
    from src.kernels.qiskit_kernels import _bits, _hadamard

    X = np.asarray(X, dtype=float)
    n = X.shape[1]
    terms = linear_blocks(n, 1) + linear_blocks(n, 2)
    if len(weights) != len(terms):
        raise ValueError(f"expected {len(terms)} weights, got {len(weights)}")
    bits = _bits(n)
    A = scales[None, :] * PI * X  # per-feature bandwidth
    out = np.empty((X.shape[0], 2**n), dtype=np.complex128)
    for s0 in range(0, X.shape[0], batch):
        xb = A[s0 : s0 + batch]
        B = xb.shape[0]
        psi = np.zeros((B, 2**n), dtype=np.complex128)
        psi[:, 0] = 1.0
        # two repetitions, matching the reps=2 feature maps used in E0
        for _rep in range(2):
            for q in range(n):
                psi = _hadamard(psi, q, n)
            for w, qs in zip(weights, terms):
                parity = np.zeros(2**n, dtype=np.int64)
                for q in qs:
                    parity ^= bits[q]
                ang = QISKIT_ALPHA * w * phi_S(xb, qs)
                psi = psi * np.exp(1j * ang[:, None] * parity[None, :])
        out[s0 : s0 + B] = psi
    return out


def _kta_from_states(psi: np.ndarray, y: np.ndarray) -> float:
    """Centred kernel-target alignment, the QKA objective (Cortes et al. 2012)."""
    K = np.abs(psi @ psi.conj().T) ** 2
    m = len(y)
    H = np.eye(m) - 1.0 / m
    Kc = H @ K @ H
    yc = y - y.mean()
    Y = np.outer(yc, yc)
    return float(np.sum(Kc * Y) / (np.linalg.norm(Kc) * np.linalg.norm(Y) + 1e-12))


def align_zz(X: np.ndarray, y: np.ndarray, alpha: float, n_iter: int = QKA_ITERS,
             batch: int = QKA_BATCH, seed: int = 0) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """SPSA maximisation of centred KTA over scales and weights (Hubregtsen et al. 2021).

    Only ``batch`` training rows enter each iteration, so the cost does not grow
    with the cohort. Returns the best (scales, weights) seen and the KTA trace.
    """
    rng = np.random.default_rng(seed)
    n = X.shape[1]
    n_terms = n + (n - 1)
    theta = np.concatenate([np.full(n, alpha), np.ones(n_terms)])  # s then w
    y = np.asarray(y, dtype=float)

    def objective(th, idx):
        s, w = np.clip(th[:n], 1e-3, None), th[n:]
        return _kta_from_states(qka_states(X[idx], s, w), y[idx])

    best_theta, best_val = theta.copy(), -np.inf
    trace = []
    for k in range(n_iter):
        idx = rng.choice(len(X), size=min(batch, len(X)), replace=False)
        ak, ck = 0.2 / (k + 1) ** 0.602, 0.1 / (k + 1) ** 0.101
        delta = rng.choice([-1.0, 1.0], size=len(theta))
        grad = (objective(theta + ck * delta, idx) - objective(theta - ck * delta, idx)) / (2 * ck) * delta
        theta = theta + ak * np.clip(grad, -5.0, 5.0)
        val = objective(theta, idx)
        trace.append(val)
        if val > best_val:
            best_theta, best_val = theta.copy(), val
    return np.clip(best_theta[:n], 1e-3, None), best_theta[n:], trace


# ---------------------------------------------------------------------------
# Driver: all three strategies on one outer split
# ---------------------------------------------------------------------------
def run_extensions(Ztr, Zte, Utr, Ute, ytr, gtr, bank, inner_seed: int = 0) -> dict[str, FitResult]:
    """``bank`` is a QuantumKernelBank over ``vstack([Utr, Ute])`` (train rows first)."""
    ntr = len(Utr)
    ytr = np.asarray(ytr)
    folds = inner_folds(ytr, gtr, 3, inner_seed)
    out: dict[str, FitResult] = {}

    def finish(K, C, params, t_kernel):
        r = svc_precomputed(K[:ntr, :ntr], ytr, K[ntr:, :ntr], C)
        r.kernel_time, r.params = t_kernel, params
        return r

    # --- strategy 6 -------------------------------------------------------
    # Classical kernel on the same Fourier features the ZZ feature map encodes, so
    # it has the circuit's frequency spectrum but none of its quantum interference.
    t = time.perf_counter()
    grams = {}
    for a in QKA_ALPHAS:
        F = fourier_features(zz_phases(np.vstack([Utr, Ute]), a))
        grams[a] = fourier_gram(F)
    tk = time.perf_counter() - t
    cands = grid_iter({"alpha": QKA_ALPHAS, "C": C_GRID})
    ev = lambda p, tr, va: svc_inner_f1(grams[p["alpha"]][:ntr, :ntr], ytr, p["C"], tr, va)  # noqa: E731
    best, _ = select_best(cands, ev, folds)
    out["matched_zz"] = finish(grams[best["alpha"]], best["C"], best, tk)

    # --- strategy 1 --------------------------------------------------------
    for fam in ("zz", "pauli"):
        t = time.perf_counter()
        Kq = {a: bank.fqk(fam, a) for a in HYBRID_ALPHAS}
        Kr = {}
        for g in HYBRID_GAMMAS:
            gg = rbf_gamma(Ztr, g)
            Kr[g] = rbf_gram(np.vstack([Ztr, Zte]), None, gg)
        tk = time.perf_counter() - t
        cands = grid_iter({"lam": HYBRID_LAMBDAS, "alpha": HYBRID_ALPHAS, "gamma": HYBRID_GAMMAS, "C": C_GRID})

        def ev(p, tr, va, fam=fam):  # noqa: E731
            K = p["lam"] * Kq[p["alpha"]] + (1 - p["lam"]) * Kr[p["gamma"]]
            return svc_inner_f1(K[:ntr, :ntr], ytr, p["C"], tr, va)

        best, score = select_best(cands, ev, folds)
        K = best["lam"] * Kq[best["alpha"]] + (1 - best["lam"]) * Kr[best["gamma"]]
        r = finish(K, best["C"], best, tk)
        r.params["inner_macro_f1"] = round(score, 4)
        out[f"hybrid_{fam}"] = r

    # --- strategy 2 --------------------------------------------------------
    t = time.perf_counter()
    aligned = {}
    for a in QKA_ALPHAS:
        scales, weights, trace = align_zz(Utr, ytr, a, seed=inner_seed)
        psi = qka_states(np.vstack([Utr, Ute]), scales, weights)
        aligned[a] = (np.abs(psi @ psi.conj().T) ** 2, scales, weights, trace)
    tk = time.perf_counter() - t
    cands = grid_iter({"alpha": QKA_ALPHAS, "C": C_GRID})
    ev = lambda p, tr, va: svc_inner_f1(aligned[p["alpha"]][0][:ntr, :ntr], ytr, p["C"], tr, va)  # noqa: E731
    best, score = select_best(cands, ev, folds)
    K, scales, weights, trace = aligned[best["alpha"]]
    r = finish(K, best["C"], {"alpha0": best["alpha"], "C": best["C"],
                              "scales": np.round(scales, 4).tolist(),
                              "weights": np.round(weights, 4).tolist(),
                              "kta_trace": [round(v, 4) for v in trace],
                              "inner_macro_f1": round(score, 4)}, tk)
    out["qka_zz"] = r
    return out
