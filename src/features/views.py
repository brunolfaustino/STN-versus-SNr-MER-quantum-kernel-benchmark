"""Train-only feature views: Phys-d, PCA-d and the full bank.

``ViewPipeline.fit`` only ever sees training rows. Steps:
    winsorise (train 1-99 percentiles) -> StandardScaler -> [PCA(d)]
The optional ``to_angles`` step maps the view to ``[-1, 1]`` with a train-only
MinMax (test values clipped); quantum kernels then use ``alpha * pi * u``.
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.features.mer_features import PHYS4, PHYS8

VIEWS = {
    "phys4": dict(kind="phys", cols=PHYS4, d=4),
    "phys8": dict(kind="phys", cols=PHYS8, d=8),
    "pca4": dict(kind="pca", cols=None, d=4),
    "pca8": dict(kind="pca", cols=None, d=8),
    "full": dict(kind="full", cols=None, d=None),
}


class ViewPipeline:
    def __init__(self, view: str, all_cols: list[str], winsor=(1.0, 99.0)):
        if view not in VIEWS:
            raise ValueError(view)
        self.view = view
        self.spec = VIEWS[view]
        self.all_cols = list(all_cols)
        self.winsor = winsor

    # ---- helpers ---------------------------------------------------------
    def _select(self, X: np.ndarray) -> np.ndarray:
        if self.spec["cols"] is None:
            return X
        idx = [self.all_cols.index(c) for c in self.spec["cols"]]
        return X[:, idx]

    def fit(self, X: np.ndarray) -> "ViewPipeline":
        X = self._select(np.asarray(X, dtype=float))
        self.lo_, self.hi_ = np.percentile(X, self.winsor, axis=0)
        Xw = np.clip(X, self.lo_, self.hi_)
        self.scaler_ = StandardScaler().fit(Xw)
        Z = self.scaler_.transform(Xw)
        if self.spec["kind"] == "pca":
            self.pca_ = PCA(n_components=self.spec["d"], random_state=0).fit(Z)
            Z = self.pca_.transform(Z)
        self.mn_, self.mx_ = Z.min(axis=0), Z.max(axis=0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = self._select(np.asarray(X, dtype=float))
        Z = self.scaler_.transform(np.clip(X, self.lo_, self.hi_))
        if self.spec["kind"] == "pca":
            Z = self.pca_.transform(Z)
        return Z

    def to_angles(self, Z: np.ndarray) -> np.ndarray:
        """Map a transformed view to [-1, 1] with train-only min/max."""
        rng = np.where(self.mx_ - self.mn_ > 1e-12, self.mx_ - self.mn_, 1.0)
        U = 2.0 * (Z - self.mn_) / rng - 1.0
        return np.clip(U, -1.0, 1.0)
