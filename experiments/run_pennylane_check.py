"""PennyLane portability check. The protocol below is the whole experiment.

    python -m experiments.run_pennylane_check --all [--n-jobs 8] [--smoke]

This is not the pre-registered E2 stage 2. That rule did not fire. The runs
here ask whether PennyLane's lightning.qubit adjoint, and PennyLane's
``rescale_class_labels=True`` alignment, change numbers the project already has.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import pickle  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data.load_mer import DEFAULT_ROOT  # noqa: E402
from src.evaluation.metrics import classification_metrics, holm_adjust, paired_comparison  # noqa: E402
from src.features.mer_features import build_feature_cache, feature_columns  # noqa: E402
from src.features.views import VIEWS, ViewPipeline  # noqa: E402
from src.kernels.qiskit_kernels import QuantumKernelBank, kernel_target_alignment  # noqa: E402
from src.models.baselines import fit_predict_classical  # noqa: E402
from src.models.kernel_extensions import QKA_ALPHAS  # noqa: E402
from src.models.pennylane_vqc import agreement_report, pennylane_target_alignment, train_pennylane_vqc  # noqa: E402
from src.validation.splits import SEEDS, inner_splits, outer_splits  # noqa: E402

OUT = os.path.join(DEFAULT_ROOT, "results", "pennylane")
TASK_DIR = os.path.join(OUT, "_tasks")
E2_RAW = os.path.join(DEFAULT_ROOT, "results", "vqc", "raw_fold_results.csv")

# Locked before the runs. Two 4-qubit cells that stress different gates, and the
# single 8-qubit cell E2 would have repeated had its stability rule fired.
CROSS_CELLS = (("pca4", "z", "adam"), ("pca4", "multi", "adam"))
EIGHT_VIEWS = ("phys8", "pca8")
EIGHT_CELL = ("z", "adam")
ALIGN_VIEWS = ("phys4", "phys8", "pca4", "pca8")

_G: dict = {}


def _init():
    df = build_feature_cache()
    cols = feature_columns(df)
    _G.update(df=df, cols=cols, X=df[cols].to_numpy(), y=df["label"].to_numpy(), g=df["patient"].to_numpy())
    _G["splits"] = outer_splits(df)


def _inner_positions(train_idx, seed):
    inner_train, inner_val = next(inner_splits(_G["df"], train_idx, n_splits=3, seed=seed))
    locate = {int(ix): i for i, ix in enumerate(train_idx)}
    return (np.array([locate[int(i)] for i in inner_train]),
            np.array([locate[int(i)] for i in inner_val]))


def _task_path(tag, view, seed, fold):
    return os.path.join(TASK_DIR, f"{tag}_{view}_{seed}_{fold}.pkl")


def run_task(task):
    import torch
    torch.set_num_threads(1)
    tag, view, seed, fold, cells, with_rbf = task
    path = _task_path(tag, view, seed, fold)
    if os.path.exists(path):
        return path
    X, y, g, cols = _G["X"], _G["y"], _G["g"], _G["cols"]
    split = next(s for s in _G["splits"] if s.seed == seed and s.fold == fold)
    tr, te = split.train_idx, split.test_idx
    vp = ViewPipeline(view, cols).fit(X[tr])
    Utr, Ute = vp.to_angles(vp.transform(X[tr])), vp.to_angles(vp.transform(X[te]))
    Ztr, Zte = vp.transform(X[tr]), vp.transform(X[te])
    ytr, yte = y[tr], y[te]
    inner_train, inner_val = _inner_positions(tr, seed)
    base = dict(tag=tag, view=view, d=VIEWS[view]["d"], seed=seed, fold=fold, n_train=len(tr))
    rows = []
    if with_rbf:
        t = time.perf_counter()
        rbf = fit_predict_classical("rbf_tuned", Ztr, ytr, g[tr], Zte, seed=seed, inner_seed=seed)
        rows.append(dict(base, model="rbf_tuned", encoding="", optimizer="", steps=-1,
                         fit_time=time.perf_counter() - t,
                         **classification_metrics(yte, rbf.pred, rbf.score, rbf.proba)))
    for encoding, optimizer in cells:
        t = time.perf_counter()
        proba, info = train_pennylane_vqc(
            Utr, ytr, Ute, inner_train, inner_val, encoding, optimizer, seed=seed * 100 + fold,
        )
        pred = (proba >= 0.5).astype(int)
        rows.append(dict(base, model=f"vqc_{encoding}_{optimizer}", encoding=encoding,
                         optimizer=optimizer, steps=info["steps"], fit_time=time.perf_counter() - t,
                         **classification_metrics(yte, pred, proba, proba)))
    os.makedirs(TASK_DIR, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(pd.DataFrame(rows), f)
    os.replace(tmp, path)
    return path


def _tasks(tag, views, cells, with_rbf, smoke):
    splits = _G["splits"][:1] if smoke else _G["splits"]
    return [(tag, view, s.seed, s.fold, cells, with_rbf) for view in views for s in splits]


def _pool(todo, n_jobs):
    if not todo:
        return
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(n_jobs, initializer=_init) as pool:
        for i, _ in enumerate(pool.imap_unordered(run_task, todo), 1):
            el = time.time() - t0
            print(f"  {i}/{len(todo)} ({el / 60:.1f} min, eta {el / i * (len(todo) - i) / 60:.1f} min)",
                  flush=True)


def _load(tag):
    files = sorted(f for f in os.listdir(TASK_DIR) if f.startswith(tag + "_") and f.endswith(".pkl"))
    if not files:
        raise SystemExit(f"no {tag} results")
    return pd.concat([pickle.load(open(os.path.join(TASK_DIR, f), "rb")) for f in files], ignore_index=True)


def write_protocol():
    os.makedirs(OUT, exist_ok=True)
    payload = {
        "cross_cells": [dict(view=v, encoding=e, optimizer=o) for v, e, o in CROSS_CELLS],
        "eight_qubit": {"views": list(EIGHT_VIEWS), "encoding": EIGHT_CELL[0], "optimizer": EIGHT_CELL[1],
                        "device": "lightning.qubit", "diff_method": "adjoint"},
        "alignment": {"views": list(ALIGN_VIEWS), "alphas": list(QKA_ALPHAS), "family": "zz", "reps": 2,
                      "rows": "outer training set only"},
        "note": "E2 stage 2 stayed closed. The 8-qubit run is this portability check.",
    }
    with open(os.path.join(OUT, "protocol.json"), "w") as f:
        json.dump(payload, f, indent=2)


def run_circuit_check():
    report = agreement_report()
    with open(os.path.join(OUT, "circuit_check.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(
        "circuit check: infidelity {max_state_infidelity_after_bit_reversal:.2e}, "
        "|dz| {max_abs_z_gap:.2e}, |dgrad| {max_abs_theta_grad_gap:.2e}".format(**report),
        flush=True,
    )
    if report["max_state_infidelity_after_bit_reversal"] > 1e-8 or report["max_abs_theta_grad_gap"] > 1e-6:
        raise SystemExit("PennyLane circuit does not match the Qiskit-matched engine")
    return report


def run_train(args, tag, views, cells, with_rbf):
    todo = [t for t in _tasks(tag, views, cells, with_rbf, args.smoke) if not os.path.exists(_task_path(*t[:4]))]
    print(f"{tag}: {len(todo)} folds to run", flush=True)
    _pool(todo, args.n_jobs)


def compare_cross():
    raw = _load("cross")
    raw.to_csv(os.path.join(OUT, "cross_raw.csv"), index=False)
    e2 = pd.read_csv(E2_RAW)
    keys = ["view", "seed", "fold", "model"]
    keep = ["macro_f1", "bal_acc", "roc_auc", "pr_auc", "brier", "steps"]
    a = raw[keys + keep].rename(columns={c: f"{c}_pl" for c in keep})
    b = e2[keys + keep].rename(columns={c: f"{c}_e2" for c in keep})
    merged = a.merge(b, on=keys, how="left")
    merged["delta_macro_f1"] = merged["macro_f1_pl"] - merged["macro_f1_e2"]
    merged["delta_steps"] = merged["steps_pl"] - merged["steps_e2"]
    merged.to_csv(os.path.join(OUT, "cross_vs_e2.csv"), index=False)
    print(
        f"cross vs E2: max |d macro-F1| {merged.delta_macro_f1.abs().max():.6g}, "
        f"folds with a different step count {(merged.delta_steps != 0).sum()}/{len(merged)}",
        flush=True,
    )
    return merged


def summarize_eight():
    raw = _load("eight")
    raw.to_csv(os.path.join(OUT, "eight_raw.csv"), index=False)
    metrics = ["macro_f1", "bal_acc", "roc_auc", "pr_auc", "brier", "fit_time"]
    agg = raw.groupby(["view", "model"])[metrics].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    steps = raw[raw.steps >= 0].groupby(["view", "model"])["steps"].median()
    out = agg.reset_index().merge(steps.rename("steps_median"), on=["view", "model"], how="left")
    out.to_csv(os.path.join(OUT, "eight_summary.csv"), index=False)
    rows = []
    for view, sub in raw.groupby("view"):
        piv = sub.pivot_table(index=["seed", "fold"], columns="model", values="macro_f1")
        stat = paired_comparison(piv["vqc_z_adam"].to_numpy(), piv["rbf_tuned"].to_numpy())
        rows.append(dict(view=view, model="vqc_z_adam", reference="rbf_tuned", **stat))
    comp = pd.DataFrame(rows)
    comp["wilcoxon_p_holm"] = holm_adjust(comp["wilcoxon_p"].tolist())
    comp.to_csv(os.path.join(OUT, "eight_paired.csv"), index=False)
    print(out.to_string(index=False), flush=True)
    print(comp.to_string(index=False), flush=True)
    return out


def run_alignment():
    rows = []
    for view in ALIGN_VIEWS:
        for split in (_G["splits"][:1] if _G.get("smoke") else _G["splits"]):
            tr = split.train_idx
            vp = ViewPipeline(view, _G["cols"]).fit(_G["X"][tr])
            U = vp.to_angles(vp.transform(_G["X"][tr]))
            y = _G["y"][tr]
            bank = QuantumKernelBank(U, reps=2)
            for alpha in QKA_ALPHAS:
                K = bank.fqk("zz", alpha)
                rows.append(dict(
                    view=view, seed=split.seed, fold=split.fold, alpha=alpha, n=len(y),
                    n_pos=int((y == 1).sum()),
                    centered=kernel_target_alignment(K, y, centered=True),
                    uncentered=kernel_target_alignment(K, y, centered=False),
                    pl_rescale_true=pennylane_target_alignment(K, y, rescale_class_labels=True, map_01_to_pm1=True),
                    pl_rescale_false=pennylane_target_alignment(K, y, rescale_class_labels=False, map_01_to_pm1=True),
                    pl_raw01=pennylane_target_alignment(K, y, rescale_class_labels=True, map_01_to_pm1=False),
                ))
            print(f"  alignment {view} seed {split.seed} fold {split.fold}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "alignment.csv"), index=False)
    # Which bandwidth each definition would pick, per training fold.
    picks = []
    for key, sub in df.groupby(["view", "seed", "fold"]):
        def argmax(col, sub=sub):
            return float(sub.loc[sub[col].idxmax(), "alpha"])
        picks.append(dict(
            view=key[0], seed=key[1], fold=key[2],
            alpha_centered=argmax("centered"),
            alpha_uncentered=argmax("uncentered"),
            alpha_pl_rescale_true=argmax("pl_rescale_true"),
            alpha_pl_raw01=argmax("pl_raw01"),
        ))
    picked = pd.DataFrame(picks)
    picked.to_csv(os.path.join(OUT, "alignment_alpha.csv"), index=False)
    summary = {
        "max_abs_rescale_false_minus_uncentered": float((df.pl_rescale_false - df.uncentered).abs().max()),
        "mean_abs_rescale_true_minus_centered": float((df.pl_rescale_true - df.centered).abs().mean()),
        "mean_abs_rescale_true_minus_uncentered": float((df.pl_rescale_true - df.uncentered).abs().mean()),
        "mean_abs_raw01_minus_rescale_true": float((df.pl_raw01 - df.pl_rescale_true).abs().mean()),
        "frac_alpha_rescale_true_differs_from_centered": float(
            (picked.alpha_pl_rescale_true != picked.alpha_centered).mean()),
        "frac_alpha_uncentered_differs_from_centered": float(
            (picked.alpha_uncentered != picked.alpha_centered).mean()),
        "frac_alpha_raw01_differs_from_rescale_true": float(
            (picked.alpha_pl_raw01 != picked.alpha_pl_rescale_true).mean()),
        "n_folds": int(len(picked)),
    }
    with open(os.path.join(OUT, "alignment_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--circuit-check", action="store_true")
    ap.add_argument("--cells", action="store_true")
    ap.add_argument("--qubits8", action="store_true")
    ap.add_argument("--alignment", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    if args.all:
        args.circuit_check = args.cells = args.qubits8 = args.alignment = True
    write_protocol()
    if args.circuit_check:
        run_circuit_check()
    if args.cells or args.qubits8 or args.alignment:
        _init()
        _G["smoke"] = args.smoke
    if args.cells:
        views = sorted({v for v, _, _ in CROSS_CELLS})
        # Both cross cells share pca4, so one task computes both.
        cells = [(e, o) for v, e, o in CROSS_CELLS]
        run_train(args, "cross", views, cells, with_rbf=False)
        compare_cross()
    if args.qubits8:
        run_train(args, "eight", EIGHT_VIEWS, [EIGHT_CELL], with_rbf=True)
        summarize_eight()
    if args.alignment:
        run_alignment()


if __name__ == "__main__":
    main()
