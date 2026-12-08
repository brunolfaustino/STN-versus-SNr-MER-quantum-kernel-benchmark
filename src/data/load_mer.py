"""Loading and QC of the STN / SNr MER dataset (Medtronic LeadPoint, 24 kHz).

Naming note: the files ``raw_all_stn.*`` hold the 2,457 STN recordings and
``raw_all_snr.*`` hold the 371 SNr recordings (the descriptive markdown in
``doc/dataset_stn_snr.ipynb`` swaps the names, code and data confirm this).
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

FS = 24_000
MAX_LEN = 240_000
CLIP_UV = 250.0
TRAJ_COLS = ["patient", "trial", "side", "electrode"]
LABEL_MAP = {"STN": 0, "SNR": 1}

DEFAULT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), os.pardir, os.pardir)
)


@dataclass
class MERDataset:
    """Container holding raw signals (padded) and unified metadata."""

    data: dict  # {"STN": ndarray (n, 240000), "SNR": ndarray}
    meta: pd.DataFrame  # unified metadata, one row per recording

    def signal(self, row: pd.Series | int) -> np.ndarray:
        """Return the zero-padding-free signal of one recording (float64)."""
        r = self.meta.iloc[row] if isinstance(row, (int, np.integer)) else row
        arr = self.data[r["class"]]
        return arr[int(r["src_row"]), : int(r["length"])].astype(np.float64)


def load_mer(root: str | None = None, mmap: bool = True) -> MERDataset:
    """Load both npz/feather pairs and build a unified metadata table.

    Columns added: ``src_row`` (row in its npz), ``label`` (STN=0, SNr=1),
    ``traj_id`` (patient|trial|side|electrode) and ``rec_id`` (unique id).
    """
    root = root or DEFAULT_ROOT
    metas, data = [], {}
    for cls, stem in (("STN", "raw_all_stn"), ("SNR", "raw_all_snr")):
        meta = pd.read_feather(os.path.join(root, f"{stem}.feather")).copy()
        meta["src_row"] = np.arange(len(meta))
        meta["class"] = cls
        metas.append(meta)
        npz = np.load(os.path.join(root, f"{stem}.npz"))
        data[cls] = npz["data"]
        assert data[cls].shape[0] == len(meta), f"{stem}: rows mismatch"
    meta = pd.concat(metas, ignore_index=True)
    meta["label"] = meta["class"].map(LABEL_MAP).astype(int)
    meta["traj_id"] = (
        meta["patient"].astype(str)
        + "|" + meta["trial"].astype(str)
        + "|" + meta["side"].astype(str)
        + "|" + meta["electrode"].astype(str)
    )
    meta["rec_id"] = np.arange(len(meta))
    return MERDataset(data=data, meta=meta)


def ordered_border_trajectories(meta: pd.DataFrame) -> pd.DataFrame:
    """Trajectories having both STN and SNr with SNr strictly ventral to STN.

    Returns one row per trajectory with ``stn_max``, ``snr_min`` and the
    estimated anatomical ``border`` (midpoint, um).
    """
    stn_max = meta[meta["label"] == 0].groupby("traj_id")["depth"].max().rename("stn_max")
    snr_min = meta[meta["label"] == 1].groupby("traj_id")["depth"].min().rename("snr_min")
    b = pd.concat([stn_max, snr_min], axis=1).dropna()
    b = b[b["snr_min"] > b["stn_max"]].copy()
    b["border"] = 0.5 * (b["stn_max"] + b["snr_min"])
    return b.reset_index()


def qc_summary(ds: MERDataset, hash_check: bool = True) -> dict:
    """Dataset QC: counts, lengths, clipping rate, duplicates, border trajs."""
    m = ds.meta
    out = {
        "n_stn": int((m["label"] == 0).sum()),
        "n_snr": int((m["label"] == 1).sum()),
        "n_patients": int(m["patient"].nunique()),
        "n_trajectories": int(m["traj_id"].nunique()),
        "n_padded_recordings": int((m["length"] < MAX_LEN).sum()),
        "length_s_min": float(m["length"].min() / FS),
        "length_s_mean": float(m["length"].mean() / FS),
    }
    out["n_border_trajectories"] = int(len(ordered_border_trajectories(m)))

    clip_rates, hashes = [], {}
    n_dup = 0
    for i in range(len(m)):
        x = ds.signal(i)
        clip_rates.append(float(np.mean(np.abs(x) >= CLIP_UV - 0.01)))
        if hash_check:
            h = hashlib.md5(x.astype(np.float32).tobytes()).hexdigest()
            if h in hashes:
                n_dup += 1
            hashes[h] = i
    clip_rates = np.asarray(clip_rates)
    out["clip_rate_mean"] = float(clip_rates.mean())
    out["clip_rate_max"] = float(clip_rates.max())
    out["n_recordings_clip_gt_1pct"] = int((clip_rates > 0.01).sum())
    out["n_exact_duplicates"] = int(n_dup)
    sim = m.groupby(["patient", "side", "depth"])["electrode"].nunique()
    out["simultaneous_electrode_counts"] = {int(k): int(v) for k, v in sim.value_counts().items()}
    return out


if __name__ == "__main__":
    import json

    ds = load_mer()
    print(json.dumps(qc_summary(ds), indent=2))
