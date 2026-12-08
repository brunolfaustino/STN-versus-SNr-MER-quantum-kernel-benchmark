"""Stateless per-recording MER feature bank (physiological biomarkers).

Every feature is computed from a single recording only (no cross-recording
statistics), so the cache is leakage-free by construction. Any scaling / PCA
is fitted later, strictly inside training folds.

Design notes
------------
* The LeadPoint passband (~100 Hz - 5 kHz) leaves <0.5 % of the raw power in
  13-30 Hz, so beta / gamma are measured on the *demodulated* 300-3000 Hz
  MUA envelope (rectified, 24x block-averaged to 1 kHz).
* Envelope spectra are computed on the mean-normalised envelope so the
  features are amplitude invariant (impedance differences across trajectories).
"""
from __future__ import annotations

import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd
import pywt
from scipy import signal, stats

from src.data.load_mer import DEFAULT_ROOT, FS, load_mer

EPS = 1e-12

# ---- feature views ---------------------------------------------------------
# Locked a priori from physiology (before any quantum benchmarking):
#   background energy, spectral shape, DLOR beta biomarker, firing regularity.
PHYS4 = ["log_rms", "mua_hi_lo_ratio", "env_beta", "isi_cv"]
PHYS8 = PHYS4 + ["env_gamma", "log_tkeo_mean", "burst_index", "spectral_entropy"]

_SPEC_BANDS = {
    "hfo_100_300": (100, 300),
    "mua_300_500": (300, 500),
    "mua_500_1000": (500, 1000),
    "mua_1000_3000": (1000, 3000),
    "mua_3000_5000": (3000, 5000),
}
_ENV_BANDS = {
    "env_theta": (4, 8),
    "env_alpha": (8, 13),
    "env_beta": (13, 30),
    "env_gamma": (30, 100),
}

_NOTCH = [signal.iirnotch(f0, Q=30.0, fs=FS) for f0 in (50.0, 100.0, 150.0)]
_SOS_MUA = signal.butter(3, [300.0, 3000.0], btype="band", fs=FS, output="sos")


def clean_signal(x: np.ndarray) -> np.ndarray:
    """DC removal + zero-phase notch at 50/100/150 Hz line harmonics."""
    x = x - x.mean()
    for b, a in _NOTCH:
        x = signal.filtfilt(b, a, x)
    return x


def _bandpower(f: np.ndarray, p: np.ndarray, lo: float, hi: float) -> float:
    m = (f >= lo) & (f < hi)
    return float(np.trapezoid(p[m], f[m]))


def extract_features(x_raw: np.ndarray) -> dict:
    """Compute the full MER feature bank for one (padding-free) recording."""
    x = clean_signal(x_raw)
    dur = len(x) / FS
    feats: dict[str, float] = {}

    # --- background & amplitude -------------------------------------------
    feats["log_rms"] = np.log10(np.sqrt(np.mean(x**2)) + EPS)
    x_mua = signal.sosfiltfilt(_SOS_MUA, x)
    mad = np.median(np.abs(x_mua - np.median(x_mua))) + EPS
    feats["log_mad_mua"] = np.log10(mad)
    q75, q25 = np.percentile(x_mua, [75, 25])
    feats["log_amp_iqr"] = np.log10(q75 - q25 + EPS)
    tkeo = x_mua[1:-1] ** 2 - x_mua[:-2] * x_mua[2:]
    feats["log_tkeo_mean"] = np.log10(np.abs(tkeo.mean()) + EPS)
    feats["tkeo_cv"] = float(tkeo.std() / (np.abs(tkeo.mean()) + EPS))
    feats["kurtosis"] = float(stats.kurtosis(x_mua))

    # --- raw spectrum (Welch, ~5.9 Hz resolution) -------------------------
    f, p = signal.welch(x, fs=FS, nperseg=4096)
    tot = _bandpower(f, p, 100, 5000) + EPS
    bp = {}
    for name, (lo, hi) in _SPEC_BANDS.items():
        bp[name] = _bandpower(f, p, lo, hi)
        feats[f"log_{name}"] = np.log10(bp[name] + EPS)
    mua_lo = bp["mua_300_500"] + bp["mua_500_1000"]
    feats["mua_hi_lo_ratio"] = np.log10(bp["mua_1000_3000"] + EPS) - np.log10(mua_lo + EPS)
    m = (f >= 100) & (f < 5000)
    pn = p[m] / (p[m].sum() + EPS)
    feats["spectral_centroid"] = float(np.sum(f[m] * pn))
    feats["spectral_entropy"] = float(-np.sum(pn * np.log(pn + EPS)) / np.log(len(pn)))

    # --- demodulated MUA envelope -----------------------------------------
    env = np.abs(x_mua)
    n_blk = len(env) // 24
    env_ds = env[: n_blk * 24].reshape(n_blk, 24).mean(axis=1)
    env_ds = env_ds / (env_ds.mean() + EPS) - 1.0
    fe, pe = signal.welch(env_ds, fs=1000, nperseg=min(1024, len(env_ds)))
    for name, (lo, hi) in _ENV_BANDS.items():
        feats[name] = np.log10(_bandpower(fe, pe, lo, hi) + EPS)
    feats["env_beta_gamma_ratio"] = feats["env_beta"] - feats["env_gamma"]

    # --- spiking / bursting -----------------------------------------------
    sigma = mad / 0.6745
    pk, _ = signal.find_peaks(np.abs(x_mua), height=4.0 * sigma, distance=int(0.001 * FS))
    n_sp = len(pk)
    feats["firing_rate"] = n_sp / dur
    if n_sp >= 3:
        isi = np.diff(pk) / FS * 1000.0  # ms
        feats["isi_mean"] = float(np.log10(isi.mean()))
        feats["isi_cv"] = float(isi.std() / isi.mean())
        feats["burst_index"] = float(np.mean(isi < 10.0))
    else:
        feats["isi_mean"] = float(np.log10(dur * 1000.0))
        feats["isi_cv"] = 0.0
        feats["burst_index"] = 0.0
    feats["zcr"] = float(np.mean(np.diff(np.signbit(x_mua)) != 0))

    # --- wavelet detail energies (db4, fs=24 kHz) -------------------------
    coeffs = pywt.wavedec(x, "db4", level=6)  # [a6, d6, d5, ..., d1]
    en = np.array([np.sum(c**2) for c in coeffs[1:]])  # d6..d1
    en = en / (en.sum() + EPS)
    # d6 187-375, d5 375-750, d4 750-1500, d3 1500-3000 Hz
    for lvl, e in zip((6, 5, 4, 3), en[:4]):
        feats[f"wav_d{lvl}"] = np.log10(e + EPS)
    return feats


FEATURE_COLS = None  # filled lazily


# ---- parallel cache builder -----------------------------------------------
_DS = None


def _worker(rec_id: int):
    x = _DS.signal(int(rec_id))
    try:
        return rec_id, extract_features(x)
    except Exception as e:  # pragma: no cover
        print(f"rec {rec_id} failed: {e}", file=sys.stderr)
        return rec_id, None


def build_feature_cache(
    root: str | None = None,
    out_path: str | None = None,
    n_jobs: int | None = None,
    force: bool = False,
) -> pd.DataFrame:
    """Compute (or load) the cached feature table, one row per recording."""
    global _DS
    root = root or DEFAULT_ROOT
    out_path = out_path or os.path.join(root, "artifacts", "features_mer.parquet")
    if os.path.exists(out_path) and not force:
        return pd.read_parquet(out_path)

    _DS = load_mer(root)
    n_jobs = n_jobs or max(1, (os.cpu_count() or 2) - 1)
    ids = _DS.meta["rec_id"].to_numpy()
    ctx = mp.get_context("fork")  # share the signal arrays copy-on-write
    with ctx.Pool(n_jobs) as pool:
        res = pool.map(_worker, ids, chunksize=8)
    res = dict(res)
    bad = [i for i, v in res.items() if v is None]
    if bad:
        raise RuntimeError(f"feature extraction failed for {len(bad)} recordings: {bad[:10]}")
    F = pd.DataFrame([res[i] for i in ids])
    meta_cols = ["rec_id", "patient", "trial", "side", "electrode", "depth",
                 "length", "class", "label", "traj_id"]
    df = pd.concat([_DS.meta[meta_cols].reset_index(drop=True), F], axis=1)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_parquet(out_path, index=False)
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    meta = {"rec_id", "patient", "trial", "side", "electrode", "depth",
            "length", "class", "label", "traj_id"}
    return [c for c in df.columns if c not in meta]


if __name__ == "__main__":
    df = build_feature_cache(force="--force" in sys.argv)
    cols = feature_columns(df)
    print(df.shape, len(cols), "features")
    print(df[cols].describe().T[["mean", "std", "min", "max"]])
    print("NaN:", int(df[cols].isna().sum().sum()), "Inf:", int(np.isinf(df[cols]).sum().sum()))
