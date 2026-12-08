"""E2 variational-classifier grid. See doc/experiment_log.md for the pre-registered design.

    python -m experiments.run_vqc --run --aggregate [--n-jobs 8] [--smoke]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import argparse  # noqa: E402
import glob  # noqa: E402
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
from src.models.baselines import fit_predict_classical  # noqa: E402
from src.models.vqc import ENCODINGS, OPTIMIZERS, feature_states, fit_readout_logistic, train_vqc  # noqa: E402
from src.validation.splits import SEEDS, inner_splits, outer_splits  # noqa: E402

OUT = os.path.join(DEFAULT_ROOT, "results", "vqc")
TASK_DIR = os.path.join(OUT, "_tasks")
STAGE1 = ("phys4", "pca4")
_G: dict = {}


def _init():
    df = build_feature_cache()
    cols = feature_columns(df)
    _G.update(df=df, cols=cols, X=df[cols].to_numpy(), y=df["label"].to_numpy(), g=df["patient"].to_numpy())


def _task_path(view, seed, fold):
    return os.path.join(TASK_DIR, f"{view}_{seed}_{fold}.pkl")


def _inner_positions(df, train_idx, seed):
    inner_train, inner_val = next(inner_splits(df, train_idx, n_splits=3, seed=seed))
    locate = {int(ix): i for i, ix in enumerate(train_idx)}
    return (np.array([locate[int(i)] for i in inner_train]),
            np.array([locate[int(i)] for i in inner_val]))


def run_task(task):
    import torch
    torch.set_num_threads(1)
    view, seed, fold = task
    path = _task_path(view, seed, fold)
    if os.path.exists(path):
        return path
    df, X, y, g, cols = _G["df"], _G["X"], _G["y"], _G["g"], _G["cols"]
    split = next(s for s in _G["splits"] if s.seed == seed and s.fold == fold)
    tr, te = split.train_idx, split.test_idx
    vp = ViewPipeline(view, cols).fit(X[tr])
    Utr, Ute = vp.to_angles(vp.transform(X[tr])), vp.to_angles(vp.transform(X[te]))
    Ztr, Zte = vp.transform(X[tr]), vp.transform(X[te])
    ytr, yte = y[tr], y[te]
    inner_train, inner_val = _inner_positions(df, tr, seed)
    base = dict(view=view, d=VIEWS[view]["d"], seed=seed, fold=fold, n_train=len(tr))
    rows = []

    t = time.perf_counter()
    rbf = fit_predict_classical("rbf_tuned", Ztr, ytr, g[tr], Zte, seed=seed, inner_seed=seed)
    rows.append(dict(base, model="rbf_tuned", encoding="", optimizer="", steps=-1,
                     fit_time=time.perf_counter() - t, params="{}",
                     **classification_metrics(yte, rbf.pred, rbf.score, rbf.proba)))

    wanted = _G.get("only")
    for encoding in ENCODINGS:
        if wanted and not wanted.startswith(f"vqc_{encoding}_"):
            continue
        psi_tr = feature_states(Utr, encoding)
        psi_te = feature_states(Ute, encoding)
        t = time.perf_counter()
        proba = fit_readout_logistic(psi_tr, ytr, psi_te)
        pred = (proba >= 0.5).astype(int)
        rows.append(dict(base, model=f"zreadout_{encoding}", encoding=encoding, optimizer="",
                         steps=-1, fit_time=time.perf_counter() - t, params="{}",
                         **classification_metrics(yte, pred, proba, proba)))
        for optimizer in OPTIMIZERS:
            if wanted and wanted != f"vqc_{encoding}_{optimizer}":
                continue
            t = time.perf_counter()
            proba, info = train_vqc(psi_tr, ytr, psi_te, inner_train, inner_val, optimizer,
                                    seed=seed * 100 + fold)
            pred = (proba >= 0.5).astype(int)
            rows.append(dict(base, model=f"vqc_{encoding}_{optimizer}", encoding=encoding,
                             optimizer=optimizer, steps=info["steps"],
                             fit_time=time.perf_counter() - t, params=json.dumps(info),
                             **classification_metrics(yte, pred, proba, proba)))

    os.makedirs(TASK_DIR, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(pd.DataFrame(rows), f)
    os.replace(tmp, path)
    return path


def _tasks(views, smoke):
    splits = _G["splits"][:1] if smoke else _G["splits"]
    return [(v, s.seed, s.fold) for v in views for s in splits]


def run(args):
    _init()
    _G["splits"] = outer_splits(_G["df"])
    tasks = _tasks(STAGE1, args.smoke)
    todo = [t for t in tasks if not os.path.exists(_task_path(*t))]
    print(f"E2 stage 1: {len(tasks)} tasks, {len(todo)} to run, n_jobs={args.n_jobs}", flush=True)
    _pool(todo, args.n_jobs)


def run_stage2(args):
    """Repeat the single stable cell at 8 qubits, if the pre-registered rule fires."""
    raw = pd.read_csv(os.path.join(OUT, "raw_fold_results.csv"))
    chosen = stable_cell(raw)
    with open(os.path.join(OUT, "stage2_decision.json"), "w") as f:
        json.dump({"stable_cell": chosen}, f, indent=2)
    if chosen is None:
        print("E2 stage 2: no cell beat the tuned RBF-SVM on all three seeds in both views", flush=True)
        return
    _init()
    _G["splits"] = outer_splits(_G["df"])
    _G["only"] = chosen
    tasks = _tasks(("phys8", "pca8"), smoke=False)
    todo = [t for t in tasks if not os.path.exists(_task_path(*t))]
    print(f"E2 stage 2: {chosen} on phys8 and pca8, {len(todo)} tasks", flush=True)
    _pool(todo, args.n_jobs, only=chosen)


def _worker_init(only):
    """Each spawned worker loads the data itself; nothing is inherited from the parent."""
    _init()
    _G["splits"] = outer_splits(_G["df"])
    if only:
        _G["only"] = only


def _pool(todo, n_jobs, only=None):
    if not todo:
        return
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(n_jobs, initializer=_worker_init, initargs=(only,)) as pool:
        for i, _ in enumerate(pool.imap_unordered(run_task, todo), 1):
            if i % 5 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"  {i}/{len(todo)} ({el / 60:.1f} min, eta {el / i * (len(todo) - i) / 60:.1f} min)",
                      flush=True)


def stable_cell(raw: pd.DataFrame) -> str | None:
    """The pre-registered 8-qubit rule. Returns the model name, or None."""
    found = []
    for encoding in ENCODINGS:
        for optimizer in OPTIMIZERS:
            model = f"vqc_{encoding}_{optimizer}"
            gaps = []
            for view in STAGE1:
                for seed in SEEDS:
                    sub = raw[(raw.view == view) & (raw.seed == seed)]
                    gap = sub.loc[sub.model == model, "macro_f1"].mean() - sub.loc[sub.model == "rbf_tuned", "macro_f1"].mean()
                    gaps.append(gap)
            if all(g > 0 for g in gaps):
                found.append((model, float(np.mean(gaps))))
    if not found:
        return None
    found.sort(key=lambda item: item[1], reverse=True)
    return found[0][0]


def aggregate(args=None):
    files = sorted(glob.glob(os.path.join(TASK_DIR, "*.pkl")))
    if not files:
        raise SystemExit("no E2 task results found")
    raw = pd.concat([pickle.load(open(f, "rb")) for f in files], ignore_index=True)
    os.makedirs(OUT, exist_ok=True)
    raw.to_csv(os.path.join(OUT, "raw_fold_results.csv"), index=False)
    metrics = ["macro_f1", "bal_acc", "roc_auc", "pr_auc", "brier", "fit_time"]
    agg = raw.groupby(["view", "model"])[metrics].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    steps = raw[raw.steps >= 0].groupby(["view", "model"])["steps"].median()
    out = agg.reset_index()
    out = out.merge(steps.rename("steps_median"), on=["view", "model"], how="left")
    out.to_csv(os.path.join(OUT, "summary_stats.csv"), index=False)

    rows = []
    for view, sub in raw.groupby("view"):
        piv = sub.pivot_table(index=["seed", "fold"], columns="model", values="macro_f1")
        vqc_models = [c for c in piv.columns if c.startswith("vqc_")]
        for model in vqc_models:
            encoding = model.split("_")[1]
            for ref in ("rbf_tuned", f"zreadout_{encoding}"):
                stat = paired_comparison(piv[model].to_numpy(), piv[ref].to_numpy())
                rows.append(dict(view=view, model=model, reference=ref, **stat))
    comp = pd.DataFrame(rows)
    if len(comp):
        comp["wilcoxon_p_holm"] = holm_adjust(comp["wilcoxon_p"].tolist())
    comp.to_csv(os.path.join(OUT, "paired_comparisons.csv"), index=False)
    print(f"aggregated {len(files)} E2 tasks -> {OUT}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--stage2", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    if args.run:
        run(args)
    if args.aggregate:
        aggregate(args)
    if args.stage2:
        run_stage2(args)
        aggregate(args)


if __name__ == "__main__":
    main()
