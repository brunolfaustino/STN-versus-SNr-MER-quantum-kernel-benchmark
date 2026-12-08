"""PennyLane port: wire order, rotation convention, adjoint gradient, target alignment."""
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.insert(0, ROOT)

from src.kernels.qiskit_kernels import kernel_target_alignment  # noqa: E402
from src.models.pennylane_vqc import (  # noqa: E402
    PennyLaneHead, bit_reverse_state, expectations, pennylane_state, pennylane_target_alignment,
)
from src.models.vqc import CircuitHead, _loss, feature_states, n_ansatz_params, two_local, z_expectations  # noqa: E402


def _torch_state(encoding, x, theta):
    psi0 = feature_states(x[None, :], encoding)
    return two_local(torch.tensor(psi0), torch.tensor(theta, dtype=torch.float64), len(x)).detach().numpy()[0]


@pytest.mark.parametrize("encoding", ["z", "zz", "multi"])
@pytest.mark.parametrize("n", [4, 8])
def test_state_matches_qiskit_order_after_bit_reversal(encoding, n):
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, n)
    theta = rng.normal(0.0, 0.2, n_ansatz_params(n))
    pl = pennylane_state(x, theta, encoding)
    ref = _torch_state(encoding, x, theta)
    assert abs(np.vdot(pl, ref)) ** 2 < 0.99  # raw layouts differ
    assert abs(np.vdot(bit_reverse_state(pl, n), ref)) ** 2 == pytest.approx(1.0, abs=1e-8)


@pytest.mark.parametrize("encoding", ["z", "zz", "multi"])
def test_wire_expectations_match_without_reversing_features(encoding):
    rng = np.random.default_rng(1)
    n, batch = 4, 7
    x = rng.uniform(-1, 1, (batch, n))
    theta = torch.tensor(rng.normal(0.0, 0.2, n_ansatz_params(n)), dtype=torch.float64)
    got = expectations(x, theta, encoding)
    ref = z_expectations(two_local(torch.tensor(feature_states(x, encoding)), theta, n), n)
    np.testing.assert_allclose(got.detach().numpy(), ref.detach().numpy(), atol=1e-8)
    # Feature q belongs on wire q. Reversing the columns moves ⟨Z⟩ to the other wires.
    flipped = expectations(x[:, ::-1].copy(), theta, encoding).detach().numpy()
    assert not np.allclose(flipped, ref.detach().numpy(), atol=1e-3)


def test_adjoint_gradient_matches_torch_statevector():
    rng = np.random.default_rng(2)
    n, batch = 4, 9
    x = rng.uniform(-1, 1, (batch, n))
    y = torch.tensor(rng.integers(0, 2, batch), dtype=torch.float64)
    rows = torch.arange(batch)
    pl = PennyLaneHead(x, n, seed=3, encoding="multi")
    th = CircuitHead(feature_states(x, "multi"), n, seed=3)
    np.testing.assert_allclose(pl.theta.detach().numpy(), th.theta.detach().numpy())
    np.testing.assert_allclose(pl.w.detach().numpy(), th.w.detach().numpy())
    g_pl = torch.autograd.grad(_loss(pl, rows, y, 2.5), pl.parameters())
    g_th = torch.autograd.grad(_loss(th, rows, y, 2.5), th.parameters())
    for a, b in zip(g_pl, g_th):
        np.testing.assert_allclose(a.detach().numpy(), b.detach().numpy(), atol=1e-8)


def test_one_adam_step_stays_on_the_torch_trajectory():
    rng = np.random.default_rng(4)
    n, batch = 3, 11
    x = rng.uniform(-1, 1, (batch, n))
    y = torch.tensor(rng.integers(0, 2, batch), dtype=torch.float64)
    rows = torch.arange(batch)
    pl = PennyLaneHead(x, n, seed=5, encoding="zz")
    th = CircuitHead(feature_states(x, "zz"), n, seed=5)
    for head in (pl, th):
        opt = torch.optim.Adam(head.parameters(), lr=0.02)
        opt.zero_grad()
        _loss(head, rows, y, 1.7).backward()
        opt.step()
    np.testing.assert_allclose(pl.theta.detach().numpy(), th.theta.detach().numpy(), atol=1e-8)
    np.testing.assert_allclose(pl.w.detach().numpy(), th.w.detach().numpy(), atol=1e-8)
    np.testing.assert_allclose(float(pl.b.detach()), float(th.b.detach()), atol=1e-8)


def _library_alignment(K, y_pm1, rescale):
    import pennylane as qml

    index = {row.tobytes(): i for i, row in enumerate(np.eye(len(K)))}

    def kernel(a, b):
        i = index[np.asarray(a, dtype=float).tobytes()]
        j = index[np.asarray(b, dtype=float).tobytes()]
        return float(K[i, j])

    # Rows are the identity so each datapoint's bytes select a Gram index.
    return float(qml.kernels.target_alignment(
        np.eye(len(K)), np.asarray(y_pm1, dtype=float), kernel, rescale_class_labels=rescale,
    ))


def test_rescale_flag_is_class_size_weighting_not_a_01_remap():
    rng = np.random.default_rng(6)
    m = 12
    # Unbalanced on purpose: PennyLane divides each label by its class count.
    y01 = np.array([0] * 9 + [1] * 3)
    A = rng.normal(size=(m, m))
    K = A @ A.T
    np.fill_diagonal(K, np.diag(K) + 0.5)  # keep it a harmless Gram stand-in
    y_pm = 2.0 * y01 - 1.0

    ours = pennylane_target_alignment(K, y01, rescale_class_labels=True, map_01_to_pm1=True)
    assert ours == pytest.approx(_library_alignment(K, y_pm, True), abs=1e-10)
    unscaled = pennylane_target_alignment(K, y01, rescale_class_labels=False, map_01_to_pm1=True)
    assert unscaled == pytest.approx(_library_alignment(K, y_pm, False), abs=1e-10)
    # rescale=False with ±1 labels is the project's uncentered alignment, up to a 1e-12 floor.
    project = kernel_target_alignment(K, y01, centered=False)
    assert unscaled == pytest.approx(project, abs=1e-8)
    # The flag is not that remap: class-size weights move the value on an unbalanced set.
    assert ours != pytest.approx(unscaled, abs=1e-4)
    # Passing raw {0, 1} into the flag zeros the label-0 class instead of sending it to -1.
    footgun = pennylane_target_alignment(K, y01, rescale_class_labels=True, map_01_to_pm1=False)
    assert footgun == pytest.approx(_library_alignment(K, y01, True), abs=1e-10)
    assert footgun != pytest.approx(ours, abs=1e-4)
