"""Leakage and quantum-kernel correctness tests.

Run:  python -m pytest tests -q
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.insert(0, ROOT)

from src.evaluation.metrics import estimate_border, holm_adjust, paired_comparison  # noqa: E402
from src.features.mer_features import feature_columns  # noqa: E402
from src.features.views import ViewPipeline  # noqa: E402
from src.kernels import qiskit_kernels as qk  # noqa: E402
from src.validation.splits import (  # noqa: E402
    assert_no_patient_overlap, inner_splits, outer_splits, subsample_patients,
)

FEATS = os.path.join(ROOT, "artifacts", "features_mer.parquet")


@pytest.fixture(scope="module")
def df():
    if not os.path.exists(FEATS):
        pytest.skip("feature cache missing: run python -m src.features.mer_features")
    return pd.read_parquet(FEATS)


# ---------------------------------------------------------------- leakage --
def test_outer_inner_and_lowdata_have_zero_patient_overlap(df):
    splits = outer_splits(df)
    assert len(splits) == 15
    for s in splits:
        assert_no_patient_overlap(df, s.train_idx, s.test_idx)
        assert len(np.intersect1d(s.train_idx, s.test_idx)) == 0
        for tr, va in inner_splits(df, s.train_idx):
            assert_no_patient_overlap(df, tr, va)
            assert_no_patient_overlap(df, tr, s.test_idx)
            assert_no_patient_overlap(df, va, s.test_idx)
        for n in (10, 20, 40, None):
            sub = subsample_patients(df, s.train_idx, n, seed=s.seed)
            assert set(sub) <= set(s.train_idx)
            assert_no_patient_overlap(df, sub, s.test_idx)
            if n is not None:
                assert df.iloc[sub]["patient"].nunique() <= n
                assert df.iloc[sub]["label"].nunique() == 2  # both classes present


def test_every_patient_appears_in_exactly_one_test_fold_per_seed(df):
    for seed in (7, 42, 123):
        seen = []
        for s in [s for s in outer_splits(df) if s.seed == seed]:
            seen.extend(df.iloc[s.test_idx]["patient"].unique())
        assert len(seen) == len(set(seen)) == df["patient"].nunique()


def test_view_pipeline_is_train_only(df):
    cols = feature_columns(df)
    X = df[cols].to_numpy()
    s = outer_splits(df)[0]
    for view in ("phys8", "pca8", "pca4"):
        a = ViewPipeline(view, cols).fit(X[s.train_idx])
        # corrupting the test rows must not change the fitted statistics
        X2 = X.copy()
        X2[s.test_idx] += 1e3
        b = ViewPipeline(view, cols).fit(X2[s.train_idx])
        np.testing.assert_allclose(a.transform(X[s.train_idx]), b.transform(X2[s.train_idx]))
        U = a.to_angles(a.transform(X[s.test_idx]))
        assert U.min() >= -1 - 1e-12 and U.max() <= 1 + 1e-12
        assert a.transform(X[:5]).shape[1] == (4 if view.endswith("4") else 8)


# ---------------------------------------------------------------- kernels --
@pytest.mark.parametrize("n", [3, 4])
@pytest.mark.parametrize("paulis", [["Z", "ZZ"], ["X", "Z", "ZZ"], ["Z", "ZZ", "ZZZ"]])
def test_fast_engine_matches_qiskit_statevector(n, paulis):
    rng = np.random.default_rng(1)
    X = rng.uniform(-np.pi, np.pi, (5, n))
    a = qk.fast_states(X, paulis)
    b = qk.qiskit_states(X, paulis)
    fid = np.abs(np.sum(a.conj() * b, axis=1)) ** 2
    np.testing.assert_allclose(fid, 1.0, atol=1e-10)
    np.testing.assert_allclose(np.linalg.norm(a, axis=1), 1.0, atol=1e-10)


@pytest.mark.parametrize("family", ["zz", "pauli"])
def test_fqk_gram_symmetric_psd_unit_diagonal(family):
    rng = np.random.default_rng(2)
    U = rng.uniform(-1, 1, (40, 4))
    bank = qk.QuantumKernelBank(U)
    K = bank.fqk(family, 0.5)
    np.testing.assert_allclose(K, K.T, atol=1e-12)
    np.testing.assert_allclose(np.diag(K), 1.0, atol=1e-10)
    assert np.linalg.eigvalsh(K).min() > -1e-9
    assert K.min() >= -1e-12 and K.max() <= 1 + 1e-10


def test_fqk_qiskit_backend_gram_equals_fast_backend():
    rng = np.random.default_rng(3)
    U = rng.uniform(-1, 1, (12, 4))
    Kf = qk.QuantumKernelBank(U, backend="fast").fqk("pauli", 0.7)
    Kq = qk.QuantumKernelBank(U, backend="qiskit").fqk("pauli", 0.7)
    np.testing.assert_allclose(Kf, Kq, atol=1e-10)


def test_pqk_matches_qiskit_partial_trace_and_is_psd():
    from qiskit.quantum_info import Statevector, partial_trace

    rng = np.random.default_rng(4)
    n = 4
    X = rng.uniform(-np.pi, np.pi, (8, n))
    psi = qk.fast_states(X, ["Z", "ZZ"])
    R = qk.bloch_vectors(psi, n)
    # per-qubit RDMs and Frobenius distances against Qiskit's partial_trace
    rhos = np.empty((len(X), n, 2, 2), dtype=complex)
    for i in range(len(X)):
        sv = Statevector(psi[i])
        for q in range(n):
            rhos[i, q] = partial_trace(sv, [k for k in range(n) if k != q]).data
    d_ref = np.zeros((len(X), len(X)))
    for q in range(n):
        diff = rhos[:, None, q] - rhos[None, :, q]
        d_ref += np.sum(np.abs(diff) ** 2, axis=(2, 3))
    d_fast = 0.5 * qk.sqdist(R)
    np.testing.assert_allclose(d_fast, d_ref, atol=1e-10)
    gamma = 0.7
    K = qk.pqk_gram(R, None, gamma)
    np.testing.assert_allclose(K, np.exp(-gamma * d_ref), atol=1e-10)
    assert np.linalg.eigvalsh(K).min() > -1e-9
    np.testing.assert_allclose(K, K.T, atol=1e-12)


def test_alpha_to_zero_makes_kernel_constant_and_large_alpha_concentrates():
    rng = np.random.default_rng(5)
    U = rng.uniform(-1, 1, (60, 8))
    bank = qk.QuantumKernelBank(U)
    K_small = bank.fqk("zz", 1e-3)
    assert K_small.min() > 0.99
    K_big = bank.fqk("zz", 1.0)
    off = K_big[~np.eye(60, dtype=bool)]
    assert off.mean() < 0.1  # exponential concentration at 8 qubits, alpha=1


# ------------------------------------------------------------------ stats --
def test_border_estimation_and_stats_helpers():
    d = np.array([-2000, -1000, 0, 1000, 2000])
    p = np.array([0.02, 0.05, 0.1, 0.9, 0.95])
    assert estimate_border(d, p) == 500.0
    a = np.array([0.6, 0.7, 0.65, 0.72, 0.68, 0.7])
    b = a - 0.05
    r = paired_comparison(a, b, n_boot=200)
    assert r["mean_gap"] == pytest.approx(0.05) and r["frac_a_better"] == 1.0
    assert holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
