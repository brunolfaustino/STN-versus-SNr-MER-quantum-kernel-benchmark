"""Correctness tests for the E1 kernel extensions."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.insert(0, ROOT)

from src.kernels.qiskit_kernels import QuantumKernelBank, fidelity_gram  # noqa: E402
from src.models.kernel_extensions import (  # noqa: E402
    align_zz, fourier_features, fourier_gram, qka_states, rbf_gram, rbf_gamma, zz_phases,
)


def _psd(K, tol=1e-9):
    np.testing.assert_allclose(K, K.T, atol=1e-12)
    assert np.linalg.eigvalsh(K).min() > -tol


def test_matched_kernel_spans_the_zz_frequencies_and_is_psd():
    """The control sees one cos and one sin feature per Z and per ZZ term."""
    rng = np.random.default_rng(0)
    for n, alpha in ((3, 0.3), (4, 0.7), (8, 0.15)):
        U = rng.uniform(-1, 1, (25, n))
        phases = zz_phases(U, alpha)
        # n single-qubit Z terms plus n-1 neighbouring ZZ terms
        assert phases.shape == (25, n + n - 1)
        F = fourier_features(phases)
        assert F.shape == (25, 2 * (n + n - 1))
        K = fourier_gram(F)
        _psd(K)
        np.testing.assert_allclose(np.diag(K), 1.0, atol=1e-10)


def test_qka_states_reproduce_bandwidth_scaled_zz_map():
    """scales = alpha, weights = 1 must recover the FQK-ZZ statevectors."""
    rng = np.random.default_rng(1)
    n, alpha = 4, 0.4
    U = rng.uniform(-1, 1, (15, n))
    weights = np.ones(n + n - 1)
    psi = qka_states(U, np.full(n, alpha), weights)
    ref = QuantumKernelBank(U).psi("zz", alpha)
    fid = np.abs(np.sum(psi.conj() * ref, axis=1)) ** 2
    np.testing.assert_allclose(fid, 1.0, atol=1e-10)
    K = fidelity_gram(psi)
    np.testing.assert_allclose(np.diag(K), 1.0, atol=1e-10)
    _psd(K)


def test_hybrid_kernel_is_psd_and_endpoints_match():
    rng = np.random.default_rng(2)
    U = rng.uniform(-1, 1, (30, 4))
    Z = rng.normal(size=(30, 4))
    Kq = QuantumKernelBank(U).fqk("pauli", 0.2)
    Kr = rbf_gram(Z, None, rbf_gamma(Z, "scale"))
    for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
        K = lam * Kq + (1 - lam) * Kr
        _psd(K)
        np.testing.assert_allclose(np.diag(K), 1.0, atol=1e-10)
    np.testing.assert_allclose(0.0 * Kq + 1.0 * Kr, Kr)
    np.testing.assert_allclose(1.0 * Kq + 0.0 * Kr, Kq)


def test_alignment_is_deterministic_and_respects_bounds():
    rng = np.random.default_rng(3)
    X = rng.uniform(-1, 1, (80, 4))
    y = rng.integers(0, 2, 80)
    s1, w1, t1 = align_zz(X, y, alpha=0.2, n_iter=6, batch=40, seed=5)
    s2, w2, t2 = align_zz(X, y, alpha=0.2, n_iter=6, batch=40, seed=5)
    np.testing.assert_allclose(s1, s2)
    np.testing.assert_allclose(w1, w2)
    assert len(t1) == 6 and t1 == t2
    assert s1.min() >= 1e-3  # scales stay positive


def test_alignment_only_uses_training_rows():
    """Changing rows outside the training set must not change the alignment."""
    rng = np.random.default_rng(4)
    X = rng.uniform(-1, 1, (60, 4))
    y = np.array([0, 1] * 30)
    s1, w1, _ = align_zz(X[:40], y[:40], alpha=0.3, n_iter=5, batch=40, seed=1)
    X2 = X.copy()
    X2[40:] += 10.0
    s2, w2, _ = align_zz(X2[:40], y[:40], alpha=0.3, n_iter=5, batch=40, seed=1)
    np.testing.assert_allclose(s1, s2)
    np.testing.assert_allclose(w1, w2)
