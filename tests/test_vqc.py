"""The E2 variational circuit matches Qiskit, and its gradient is analytic."""
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.insert(0, ROOT)

from src.models.vqc import (  # noqa: E402
    CircuitHead, _loss, feature_states, multi_axis_states, n_ansatz_params, two_local, z_expectations,
)


def _qiskit_state(encoding: str, x: np.ndarray, theta: np.ndarray) -> np.ndarray:
    from qiskit.circuit.library import TwoLocal, z_feature_map, zz_feature_map
    from qiskit.quantum_info import Statevector

    n = len(x)
    if encoding == "z":
        feat = z_feature_map(n, reps=1)
    elif encoding == "zz":
        feat = zz_feature_map(n, reps=1, entanglement="linear")
    else:
        from qiskit import QuantumCircuit
        from qiskit.circuit import Parameter

        feat = QuantumCircuit(n)
        ps = [Parameter(f"x{q}") for q in range(n)]
        for q in range(n):
            feat.rx(2 * ps[q], q)
            feat.ry(2 * ps[q], q)
            feat.rz(2 * ps[q], q)
    ansatz = TwoLocal(n, ["ry", "rz"], "cx", "linear", reps=1)
    qc = feat.compose(ansatz)
    bound = dict(zip(list(feat.parameters), x)) if encoding != "multi" else {ps[q]: float(x[q]) for q in range(n)}
    bound.update(zip(ansatz.parameters, theta))
    return np.asarray(Statevector.from_instruction(qc.assign_parameters(bound)).data)


@pytest.mark.parametrize("encoding", ["z", "zz", "multi"])
def test_circuit_matches_qiskit(encoding):
    rng = np.random.default_rng(0)
    n = 4
    x = rng.uniform(-1, 1, (3, n))
    theta = rng.normal(scale=0.2, size=n_ansatz_params(n))
    psi0 = feature_states(x, encoding)
    psi = two_local(torch.tensor(psi0), torch.tensor(theta), n).detach().numpy()
    for i in range(len(x)):
        ref = _qiskit_state(encoding, x[i], theta)
        fid = np.abs(np.vdot(psi[i], ref)) ** 2
        assert fid == pytest.approx(1.0, abs=1e-8)


def test_expectations_are_bounded_and_gradient_matches_finite_differences():
    rng = np.random.default_rng(1)
    n = 3
    U = rng.uniform(-1, 1, (5, n))
    psi0 = multi_axis_states(U)
    head = CircuitHead(psi0, n, seed=2)
    y = np.array([0, 1, 0, 1, 0])
    rows = torch.arange(len(y))
    loss = _loss(head, rows, torch.tensor(y, dtype=torch.float64), w_pos=2.0)
    grads = torch.autograd.grad(loss, head.parameters())
    analytic = np.concatenate([g.numpy().ravel() for g in grads])

    x0 = np.concatenate([head.theta.detach().numpy(), head.w.detach().numpy(), [float(head.b.detach())]])
    numerical = np.empty_like(x0)
    eps = 1e-6
    for i in range(len(x0)):
        plus, minus = x0.copy(), x0.copy()
        plus[i] += eps
        minus[i] -= eps
        numerical[i] = (_value(head, plus, y) - _value(head, minus, y)) / (2 * eps)
    np.testing.assert_allclose(analytic, numerical, atol=1e-5)
    z = z_expectations(torch.tensor(psi0), n)
    assert torch.all(z <= 1 + 1e-8) and torch.all(z >= -1 - 1e-8)


def _value(head, x, y) -> float:
    from src.models.vqc import unpack

    unpack(head, x)
    with torch.no_grad():
        return float(_loss(head, torch.arange(len(y)), torch.tensor(y, dtype=torch.float64), 2.0))
