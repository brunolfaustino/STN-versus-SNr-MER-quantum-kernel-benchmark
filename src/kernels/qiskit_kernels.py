"""Qiskit-defined quantum kernels: FQK-ZZ, FQK-Pauli, bandwidth-tuned FQK, PQK.

Two exact, noiseless statevector backends are provided and cross-checked in
``tests/test_leakage_and_kernels.py``:

* ``backend="qiskit"``  - circuits from ``qiskit.circuit.library.zz_feature_map``
  / ``pauli_feature_map`` evaluated with ``Statevector`` (O(N) circuit runs;
  the reference implementation).
* ``backend="fast"``    - a vectorised NumPy statevector engine reproducing the
  exact Qiskit gate sequence (H layer, P(alpha*phi_S) parity phases with
  H basis changes for X terms) for a whole batch at once. It is numerically
  identical (fidelity 1 - 1e-12) and ~100x faster, which is what makes
  15 outer folds x 3 seeds x hyper-parameter grids feasible.

Conventions: qubit q <-> bit q of the basis-state index (Qiskit little-endian).
Gram matrices are exact squared overlaps ``K = |<phi(x)|phi(y)>|^2`` (FQK) or a
Gaussian kernel on single-qubit reduced density matrices (PQK).
"""
from __future__ import annotations

import time
from functools import reduce
from itertools import combinations

import numpy as np

PI = np.pi
KERNEL_FAMILIES = ("zz", "pauli")
DEFAULT_PAULIS = {"zz": ["Z", "ZZ"], "pauli": ["X", "Z", "ZZ"]}
QISKIT_ALPHA = 2.0  # Qiskit's own Pauli rotation factor (not the bandwidth)


# ---------------------------------------------------------------------------
# Entanglement and angle map shared by both backends
# ---------------------------------------------------------------------------
def linear_blocks(n: int, weight: int) -> list[tuple[int, ...]]:
    """Qiskit 'linear' entanglement for ``weight``-qubit Pauli strings."""
    if weight == 1:
        return [(i,) for i in range(n)]
    return [tuple(range(i, i + weight)) for i in range(n - weight + 1)]


def phi_S(X: np.ndarray, qubits: tuple[int, ...]) -> np.ndarray:
    """Qiskit default data map: x_i for |S|=1, prod(pi - x_j) otherwise."""
    if len(qubits) == 1:
        return X[:, qubits[0]]
    return reduce(lambda a, b: a * b, [PI - X[:, q] for q in qubits])


# ---------------------------------------------------------------------------
# Fast batched statevector engine
# ---------------------------------------------------------------------------
def _bits(n: int) -> np.ndarray:
    idx = np.arange(2**n)
    return np.stack([(idx >> q) & 1 for q in range(n)], axis=0)  # (n, N)


def _hadamard(psi: np.ndarray, q: int, n: int) -> np.ndarray:
    B = psi.shape[0]
    v = psi.reshape(B, 2 ** (n - q - 1), 2, 2**q)
    a, b = v[:, :, 0, :], v[:, :, 1, :]
    out = np.empty_like(v)
    s = 1.0 / np.sqrt(2.0)
    out[:, :, 0, :] = (a + b) * s
    out[:, :, 1, :] = (a - b) * s
    return out.reshape(B, 2**n)


def fast_states(
    X: np.ndarray,
    paulis: list[str],
    reps: int = 2,
    qiskit_alpha: float = QISKIT_ALPHA,
    batch: int = 512,
) -> np.ndarray:
    """Exact statevectors (B, 2^n) of Qiskit's Pauli feature map for rows of X."""
    X = np.asarray(X, dtype=float)
    n = X.shape[1]
    bits = _bits(n)
    out = np.empty((X.shape[0], 2**n), dtype=np.complex128)
    for s in range(0, X.shape[0], batch):
        xb = X[s : s + batch]
        B = xb.shape[0]
        psi = np.zeros((B, 2**n), dtype=np.complex128)
        psi[:, 0] = 1.0
        for _ in range(reps):
            for q in range(n):
                psi = _hadamard(psi, q, n)
            for pstr in paulis:
                for qs in linear_blocks(n, len(pstr)):
                    # Qiskit reverses the pauli string: char i acts on qubit qs[len-1-i]
                    ops = {qs[len(pstr) - 1 - i]: c for i, c in enumerate(pstr)}
                    if any(c not in "XZ" for c in ops.values()):
                        raise NotImplementedError("only X and Z Pauli terms supported")
                    x_qubits = [q for q, c in ops.items() if c == "X"]
                    for q in x_qubits:
                        psi = _hadamard(psi, q, n)
                    parity = np.zeros(2**n, dtype=np.int64)
                    for q in qs:
                        parity ^= bits[q]
                    ang = qiskit_alpha * phi_S(xb, qs)  # (B,)
                    psi = psi * np.exp(1j * ang[:, None] * parity[None, :])
                    for q in x_qubits:
                        psi = _hadamard(psi, q, n)
        out[s : s + B] = psi
    return out


# ---------------------------------------------------------------------------
# Qiskit reference backend
# ---------------------------------------------------------------------------
def build_circuit(n: int, paulis: list[str], reps: int = 2, entanglement: str = "linear"):
    from qiskit.circuit.library import pauli_feature_map

    return pauli_feature_map(n, reps=reps, entanglement=entanglement, paulis=paulis)


def qiskit_states(X: np.ndarray, paulis: list[str], reps: int = 2) -> np.ndarray:
    """Reference statevectors using Qiskit circuits and ``Statevector``."""
    from qiskit.quantum_info import Statevector

    X = np.asarray(X, dtype=float)
    n = X.shape[1]
    qc = build_circuit(n, paulis, reps)
    params = list(qc.parameters)
    out = np.empty((X.shape[0], 2**n), dtype=np.complex128)
    for i, x in enumerate(X):
        bound = qc.assign_parameters(dict(zip(params, x)))
        out[i] = Statevector.from_instruction(bound).data
    return out


def states(
    X: np.ndarray, family: str, reps: int = 2, backend: str = "fast", paulis=None
) -> np.ndarray:
    paulis = paulis or DEFAULT_PAULIS[family]
    if backend == "fast":
        return fast_states(X, paulis, reps)
    if backend == "qiskit":
        return qiskit_states(X, paulis, reps)
    raise ValueError(backend)


def angles_from_unit(U: np.ndarray, alpha: float) -> np.ndarray:
    """Bandwidth scaling: u in [-1, 1] -> alpha * pi * u (alpha=1 is [-pi, pi])."""
    return alpha * PI * U


# ---------------------------------------------------------------------------
# Gram matrices
# ---------------------------------------------------------------------------
def fidelity_gram(PA: np.ndarray, PB: np.ndarray | None = None) -> np.ndarray:
    PB = PA if PB is None else PB
    return np.abs(PA @ PB.conj().T) ** 2


def bloch_vectors(psi: np.ndarray, n: int) -> np.ndarray:
    """Single-qubit reduced density matrices as Bloch vectors, shape (B, 3n).

    ||rho_a - rho_b||_F^2 = 0.5 * ||r_a - r_b||^2 for each qubit.
    """
    B = psi.shape[0]
    out = np.empty((B, n, 3))
    for q in range(n):
        v = psi.reshape(B, 2 ** (n - q - 1), 2, 2**q)
        a, b = v[:, :, 0, :], v[:, :, 1, :]
        r00 = np.sum(np.abs(a) ** 2, axis=(1, 2))
        r11 = np.sum(np.abs(b) ** 2, axis=(1, 2))
        r01 = np.sum(a * b.conj(), axis=(1, 2))
        out[:, q, 0] = 2.0 * r01.real
        out[:, q, 1] = -2.0 * r01.imag
        out[:, q, 2] = r00 - r11
    return out.reshape(B, 3 * n)


def sqdist(A: np.ndarray, B: np.ndarray | None = None) -> np.ndarray:
    B = A if B is None else B
    d = (A**2).sum(1)[:, None] + (B**2).sum(1)[None, :] - 2.0 * A @ B.T
    return np.maximum(d, 0.0)


def pqk_gram(RA: np.ndarray, RB: np.ndarray | None, gamma: float) -> np.ndarray:
    """K = exp(-gamma * sum_k ||rho_k(x) - rho_k(y)||_F^2) from Bloch vectors."""
    return np.exp(-gamma * 0.5 * sqdist(RA, RB))


# ---------------------------------------------------------------------------
# Kernel geometry diagnostics
# ---------------------------------------------------------------------------
def kernel_target_alignment(K: np.ndarray, y01: np.ndarray, centered: bool = True) -> float:
    y = 2.0 * np.asarray(y01, dtype=float) - 1.0
    if centered:
        n = len(y)
        H = np.eye(n) - 1.0 / n
        Kc = H @ K @ H
        Y = np.outer(y - y.mean(), y - y.mean())
        return float(np.sum(Kc * Y) / (np.linalg.norm(Kc) * np.linalg.norm(Y) + 1e-12))
    Y = np.outer(y, y)
    return float(np.sum(K * Y) / (np.linalg.norm(K) * np.linalg.norm(Y) + 1e-12))


def gram_diagnostics(K: np.ndarray, y01: np.ndarray) -> dict:
    """KTA, off-diagonal mean/var (concentration), eigen-spectrum effective rank."""
    n = K.shape[0]
    off = K[~np.eye(n, dtype=bool)]
    ev = np.clip(np.linalg.eigvalsh((K + K.T) / 2), 0.0, None)
    p = ev / (ev.sum() + 1e-12)
    p = p[p > 1e-12]
    return {
        "kta": kernel_target_alignment(K, y01, centered=True),
        "kta_uncentered": kernel_target_alignment(K, y01, centered=False),
        "offdiag_mean": float(off.mean()),
        "offdiag_var": float(off.var()),
        "eff_rank": float(np.exp(-np.sum(p * np.log(p)))),
    }


# ---------------------------------------------------------------------------
# Convenience: build Gram matrices for a whole configuration
# ---------------------------------------------------------------------------
class QuantumKernelBank:
    """Caches statevectors / Bloch vectors per (family, alpha) for one data set.

    ``U`` are the angle-ready features in [-1, 1] for *all* rows of interest
    (train rows first, then test rows); Gram matrices are sliced by the caller.
    """

    def __init__(self, U: np.ndarray, reps: int = 2, backend: str = "fast", paulis=None):
        self.U = U
        self.n = U.shape[1]
        self.reps = reps
        self.backend = backend
        self.paulis = paulis or {}
        self._psi: dict = {}
        self._bloch: dict = {}
        self._state_time: dict = {}  # seconds spent building each (family, alpha) state set
        self.eval_seconds = 0.0

    def psi(self, family: str, alpha: float) -> np.ndarray:
        key = (family, float(alpha))
        if key not in self._psi:
            t = time.perf_counter()
            self._psi[key] = states(
                angles_from_unit(self.U, alpha), family, self.reps, self.backend,
                self.paulis.get(family),
            )
            dt = time.perf_counter() - t
            self._state_time[key] = dt
            self.eval_seconds += dt
        return self._psi[key]

    def bloch(self, family: str, alpha: float) -> np.ndarray:
        key = (family, float(alpha))
        if key not in self._bloch:
            psi = self.psi(family, alpha)
            t = time.perf_counter()
            self._bloch[key] = bloch_vectors(psi, self.n)
            self._state_time[key] = self._state_time.get(key, 0.0) + time.perf_counter() - t
        return self._bloch[key]

    def fqk(self, family: str, alpha: float) -> np.ndarray:
        t = time.perf_counter()
        K = fidelity_gram(self.psi(family, alpha))
        self.eval_seconds += time.perf_counter() - t
        return K

    def pqk(self, family: str, alpha: float, gamma: float) -> np.ndarray:
        t = time.perf_counter()
        R = self.bloch(family, alpha)
        K = pqk_gram(R, None, gamma)
        self.eval_seconds += time.perf_counter() - t
        return K
