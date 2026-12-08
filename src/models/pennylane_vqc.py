"""PennyLane port of the E2 classifier and of PennyLane's target alignment.

The logical circuit is the Qiskit one. Wire ``q`` carries feature ``q``, the
linear CNOTs run from ``q`` to ``q + 1``, and the readout is ``⟨Z⟩`` on wire
``q``. PennyLane stores wire 0 as the most significant bit of the statevector
and Qiskit stores qubit 0 as the least significant bit, so the amplitude arrays
agree only after ``bit_reverse_state``. Expectation values are compared per
wire and do not need that reversal.

Rotations are ``RX``, ``RY`` and ``RZ`` with the generator ``exp(-i θ σ / 2)``,
and the Z feature map uses ``PhaseShift``, which is Qiskit's ``P`` gate.
``qml.Rot`` is a different Euler convention and is not used.

Differentiation for training is adjoint on ``lightning.qubit``. The classical
head and the E2 schedule (loss, Adam, early stopping, refit) are the ones in
``src.models.vqc``.
"""
from __future__ import annotations

import numpy as np

from src.models.vqc import (
    CircuitHead,
    _fit_adam,
    _fit_slsqp,
    _predict,
    _replay,
)

torch = None
qml = None
_NODES: dict = {}


def _libs():
    global torch, qml
    if torch is None:
        import torch as _torch

        torch = _torch
        # A Python float handed back by the torch interface follows this default.
        # Batches already come back as float64 from lightning's complex128 state.
        torch.set_default_dtype(torch.float64)
    if qml is None:
        import pennylane as _qml

        qml = _qml


def bit_reverse_state(psi: np.ndarray, n: int) -> np.ndarray:
    """PennyLane amplitudes (wire 0 is MSB) to Qiskit order (qubit 0 is LSB)."""
    psi = np.asarray(psi)
    axes = tuple(range(n - 1, -1, -1))
    return np.moveaxis(psi.reshape(psi.shape[:-1] + (2,) * n), axes, tuple(range(n))).reshape(psi.shape)


def _apply(x, theta, encoding: str, n: int) -> None:
    """Gate sequence of the E2 feature map plus one-repetition TwoLocal."""
    if encoding == "z":
        for q in range(n):
            qml.Hadamard(wires=q)
        for q in range(n):
            qml.PhaseShift(2 * x[..., q], wires=q)
    elif encoding == "zz":
        for q in range(n):
            qml.Hadamard(wires=q)
        for q in range(n):
            qml.PhaseShift(2 * x[..., q], wires=q)
        for q in range(n - 1):
            # Qiskit ZZ block: P(2 (-π + x_q)(-π + x_{q+1})) between two CNOTs.
            phi = 2 * (x[..., q] - np.pi) * (x[..., q + 1] - np.pi)
            qml.CNOT(wires=[q, q + 1])
            qml.PhaseShift(phi, wires=q + 1)
            qml.CNOT(wires=[q, q + 1])
    elif encoding == "multi":
        for q in range(n):
            qml.RX(2 * x[..., q], wires=q)
            qml.RY(2 * x[..., q], wires=q)
            qml.RZ(2 * x[..., q], wires=q)
    else:
        raise ValueError(encoding)
    for layer in range(2):
        base = layer * 2 * n
        for q in range(n):
            qml.RY(theta[base + q], wires=q)
        for q in range(n):
            qml.RZ(theta[base + n + q], wires=q)
        if layer == 0:
            for q in range(n - 1):
                qml.CNOT(wires=[q, q + 1])


def _node(n: int, encoding: str, state: bool):
    _libs()
    key = (n, encoding, state)
    if key not in _NODES:
        dev = qml.device("lightning.qubit", wires=n, c_dtype=np.complex128)
        enc, n_wires, want_state = encoding, n, state

        @qml.qnode(dev, interface="torch", diff_method=None if want_state else "adjoint")
        def circuit(x, theta):
            _apply(x, theta, enc, n_wires)
            if want_state:
                return qml.state()
            return [qml.expval(qml.PauliZ(q)) for q in range(n_wires)]

        _NODES[key] = circuit
    return _NODES[key]


def pennylane_state(x: np.ndarray, theta: np.ndarray, encoding: str) -> np.ndarray:
    """Statevector in PennyLane's wire order. ``x`` is one sample."""
    _libs()
    n = len(x)
    xt = torch.tensor(np.asarray(x, dtype=float), dtype=torch.float64)
    tt = torch.tensor(np.asarray(theta, dtype=float), dtype=torch.float64)
    with torch.no_grad():
        state = _node(n, encoding, True)(xt, tt)
    return np.asarray(state)


def expectations(x, theta, encoding: str):
    """``⟨Z⟩`` on each wire. ``x`` has shape ``(batch, n)``."""
    _libs()
    if not torch.is_tensor(x):
        x = torch.tensor(np.asarray(x, dtype=float), dtype=torch.float64)
    n = int(x.shape[-1])
    out = _node(n, encoding, False)(x, theta)
    z = torch.stack(tuple(out), dim=-1)
    return z if z.dtype == torch.float64 else z.to(torch.float64)


class PennyLaneHead(CircuitHead):
    """E2 head whose ``⟨Z⟩`` vector comes from lightning.qubit."""

    def __init__(self, features: np.ndarray, n: int, seed: int, encoding: str):
        # The placeholder state is never read. Parameter draws stay the E2 sequence.
        super().__init__(np.zeros((1, 2), dtype=np.complex128), n, seed)
        _libs()
        self.features = torch.tensor(np.asarray(features, dtype=float), dtype=torch.float64)
        self.encoding = encoding
        self._clone_extra = ("features", "encoding")

    def logits(self, rows: torch.Tensor) -> torch.Tensor:
        z = expectations(self.features[rows], self.theta, self.encoding)
        return z @ self.w + self.b


def train_pennylane_vqc(U_train, y_train, U_test, inner_train, inner_val, encoding: str,
                        optimizer: str, seed: int) -> tuple[np.ndarray, dict]:
    """Same schedule as ``train_vqc``, with adjoint expectations in place of the torch statevector."""
    n = U_train.shape[1]
    head = PennyLaneHead(U_train, n, seed, encoding)
    if optimizer == "adam":
        _, steps = _fit_adam(head, y_train, inner_train, inner_val, seed)
    elif optimizer == "slsqp":
        _, steps = _fit_slsqp(head, y_train, inner_train, inner_val)
    else:
        raise ValueError(optimizer)
    refit = PennyLaneHead(U_train, n, seed, encoding)
    refit = _replay(refit, y_train, np.arange(len(y_train)), optimizer, steps, seed)
    test_head = PennyLaneHead(U_test, n, seed, encoding)
    test_head.theta = refit.theta.detach().clone().requires_grad_(False)
    test_head.w = refit.w.detach().clone().requires_grad_(False)
    test_head.b = refit.b.detach().clone().requires_grad_(False)
    _libs()
    proba = _predict(test_head, torch.arange(len(U_test)))
    return proba, {
        "steps": int(steps),
        "optimizer": optimizer,
        "encoding": encoding,
        "backend": "lightning.qubit",
        "diff_method": "adjoint",
    }


def agreement_report() -> dict:
    """Fixed-seed gap between lightning.qubit and the Qiskit-matched torch circuit."""
    _libs()
    from src.models.vqc import (
        CircuitHead, _loss, feature_states, n_ansatz_params, two_local, z_expectations,
    )

    rng = np.random.default_rng(0)
    worst_state, worst_z, worst_grad = 0.0, 0.0, 0.0
    checked = []
    for n in (4, 8):
        for encoding in ("z", "zz", "multi"):
            x = rng.uniform(-1, 1, n)
            theta_np = rng.normal(0.0, 0.2, n_ansatz_params(n))
            pl = pennylane_state(x, theta_np, encoding)
            ref = two_local(
                torch.tensor(feature_states(x[None, :], encoding)), torch.tensor(theta_np), n
            ).detach().numpy()[0]
            infidelity = 1.0 - abs(np.vdot(bit_reverse_state(pl, n), ref)) ** 2
            batch = rng.uniform(-1, 1, (6, n))
            theta = torch.tensor(rng.normal(0.0, 0.2, n_ansatz_params(n)), dtype=torch.float64)
            z = expectations(batch, theta, encoding).detach()
            zt = z_expectations(
                two_local(torch.tensor(feature_states(batch, encoding)), theta, n), n
            ).detach()
            z_gap = float((z - zt).abs().max())
            y = torch.tensor(rng.integers(0, 2, len(batch)), dtype=torch.float64)
            rows = torch.arange(len(batch))
            head = PennyLaneHead(batch, n, seed=1, encoding=encoding)
            other = CircuitHead(feature_states(batch, encoding), n, seed=1)
            other.w = head.w.detach().clone().requires_grad_(True)
            other.b = head.b.detach().clone().requires_grad_(True)
            g = torch.autograd.grad(_loss(head, rows, y, 2.0), head.theta)[0]
            g_ref = torch.autograd.grad(_loss(other, rows, y, 2.0), other.theta)[0]
            grad_gap = float((g - g_ref).abs().max())
            worst_state = max(worst_state, float(infidelity))
            worst_z = max(worst_z, z_gap)
            worst_grad = max(worst_grad, grad_gap)
            checked.append(dict(n=n, encoding=encoding, infidelity=float(infidelity),
                                z_gap=z_gap, grad_gap=grad_gap))
    return {
        "backend": "lightning.qubit",
        "diff_method": "adjoint",
        "max_state_infidelity_after_bit_reversal": worst_state,
        "max_abs_z_gap": worst_z,
        "max_abs_theta_grad_gap": worst_grad,
        "checks": checked,
    }


def pennylane_target_alignment(K: np.ndarray, y, *, rescale_class_labels: bool,
                               map_01_to_pm1: bool) -> float:
    """``qml.kernels.target_alignment`` once the Gram matrix is already known.

    PennyLane's flag does not map ``{0, 1}`` to ``{-1, +1}``. It assumes the
    labels are already ``±1`` and, when the flag is true, divides each label by
    the size of its class (``y_i / n_{y_i}``). ``map_01_to_pm1`` is the caller's
    responsibility and is not part of the PennyLane function.
    """
    _libs()
    y = np.asarray(y, dtype=float).copy()
    if map_01_to_pm1:
        y = 2.0 * y - 1.0
    if rescale_class_labels:
        n_pos = int(np.count_nonzero(y == 1.0))
        n_neg = int(len(y) - n_pos)
        if n_pos == 0 or n_neg == 0:
            raise ValueError("target alignment needs both classes")
        y = np.where(y == 1.0, y / n_pos, y / n_neg)
    target = np.outer(y, y)
    return float(qml.math.frobenius_inner_product(K, target, normalize=True))
