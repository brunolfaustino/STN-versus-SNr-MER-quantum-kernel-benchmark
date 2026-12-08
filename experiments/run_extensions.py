"""Runner for the E1 extensions (hybrid kernels, QKA, matched-classical control).

Writes to results/extensions/ and never touches the E0 result files. Resumable:
each (view, seed, fold) is checkpointed as its own pickle.

    python -m experiments.run_extensions --run --aggregate [--n-jobs 8] [--smoke]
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

from src.data.load_mer import DEFAULT_ROOT, ordered_border_trajectories  # noqa: E402
from src.evaluation.metrics import classification_metrics, holm_adjust, paired_comparison  # noqa: E402
from src.features.mer_features import build_feature_cache, feature_columns  # noqa: E402
from src.features.views import VIEWS, ViewPipeline  # noqa: E402
from src.kernels.qiskit_kernels import QuantumKernelBank  # noqa: E402
from src.models.baselines import fit_predict_classical  # noqa: E402
from src.models.kernel_extensions import EXTENSION_MODELS, run_extensions  # noqa: E402
from src.validation.splits import outer_splits  # noqa: E402

OUT = os.path.join(DEFAULT_ROOT, "results", "extensions")
TASK_DIR = os.path.join(OUT, "_tasks")
VIEWS_E1 = ("phys4", "phys8", "pca4", "pca8")
REFERENCES = ("rbf_fixed", "rbf_tuned")
_G: dict = {}


def _init():
    df = build_feature_cache()
    cols = feature_columns(df)
    _G.update(df=df, cols=cols, X=df[cols].to_numpy(), y=df["label"].to_numpy(),
              g=df["patient"].to_numpy(), border=ordered_border_trajectories(df))


def _task_path(view, seed, fold):
    return os.path.join(TASK_DIR, f"{view}_{seed}_{fold}.pkl")


def run_task(task):
    view, seed, fold = task
    path = _task_path(view, seed, fold)
    if os.path.exists(path):
        return path
    df, X, y, g, cols = _G["df"], _G["X"], _G["y"], _G["g"], _G["cols"]
    split = next(s for s in _G["splits"] if s.seed == seed and s.fold == fold)
    tr, te = split.train_idx, split.test_idx
    vp = ViewPipeline(view, cols).fit(X[tr])
    Ztr, Zte = vp.transform(X[tr]), vp.transform(X[te])
    Utr, Ute = vp.to_angles(Ztr), vp.to_angles(Zte)
    ytr, yte = y[tr], y[te]

    bank = QuantumKernelBank(np.vstack([Utr, Ute]), backend="fast")
    models = {}
    for name in REFERENCES:
        models[name] = fit_predict_classical(name, Ztr, ytr, g[tr], Zte, seed=seed, inner_seed=seed)
    models.update(run_extensions(Ztr, Zte, Utr, Ute, ytr, g[tr], bank, inner_seed=seed))

    rows = []
    base = dict(view=view, d=VIEWS[view]["d"], seed=seed, fold=fold, n_train=len(tr))
    for name, r in models.items():
        m = classification_metrics(yte, r.pred, r.score, r.proba)
        rows.append(dict(base, model=name, fit_time=r.fit_time, kernel_time=r.kernel_time,
                         params=json.dumps(r.params, default=str), **m))
    os.makedirs(TASK_DIR, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(pd.DataFrame(rows), f)
    os.replace(tmp, path)
    return path


def run(args):
    _init()
    _G["splits"] = outer_splits(_G["df"])
    splits = _G["splits"][:1] if args.smoke else _G["splits"]
    tasks = [(v, s.seed, s.fold) for v in VIEWS_E1 for s in splits]
    todo = [t for t in tasks if not os.path.exists(_task_path(*t))]
    print(f"E1: {len(tasks)} tasks, {len(todo)} to run, n_jobs={args.n_jobs}", flush=True)
    t0 = time.time()
    ctx = mp.get_context("fork")
    with ctx.Pool(args.n_jobs) as pool:
        for i, _ in enumerate(pool.imap_unordered(run_task, todo), 1):
            if i % 5 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"  {i}/{len(todo)} ({el/60:.1f} min, eta {el/i*(len(todo)-i)/60:.1f} min)", flush=True)


def aggregate(args=None):
    files = sorted(glob.glob(os.path.join(TASK_DIR, "*.pkl")))
    if not files:
        raise SystemExit("no E1 task results found")
    raw = pd.concat([pickle.load(open(f, "rb")) for f in files], ignore_index=True)
    os.makedirs(OUT, exist_ok=True)
    raw.to_csv(os.path.join(OUT, "raw_fold_results.csv"), index=False)

    metrics = ["macro_f1", "bal_acc", "roc_auc", "pr_auc", "brier", "total_time" if False else "fit_time"]
    agg = raw.groupby(["view", "model"])[metrics].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg.reset_index().to_csv(os.path.join(OUT, "summary_stats.csv"), index=False)

    rows = []
    for view, sub in raw.groupby("view"):
        piv = sub.pivot_table(index=["seed", "fold"], columns="model", values="macro_f1")
        for model in ("hybrid_zz", "hybrid_pauli", "qka_zz"):
            for ref in ("rbf_tuned", "matched_zz"):
                r = paired_comparison(piv[model].to_numpy(), piv[ref].to_numpy())
                rows.append(dict(view=view, model=model, reference=ref, **r))
        r = paired_comparison(piv["matched_zz"].to_numpy(), piv["rbf_tuned"].to_numpy())
        rows.append(dict(view=view, model="matched_zz", reference="rbf_tuned", **r))
    comp = pd.DataFrame(rows)
    if len(comp):
        comp["wilcoxon_p_holm"] = holm_adjust(comp["wilcoxon_p"].tolist())
    comp.to_csv(os.path.join(OUT, "paired_comparisons.csv"), index=False)

    # chosen mixing weights are part of the result: how much quantum kernel was kept
    chosen = []
    for _, row in raw[raw.model.str.startswith("hybrid")].iterrows():
        p = json.loads(row["params"])
        chosen.append(dict(view=row["view"], model=row["model"], seed=row["seed"],
                           fold=row["fold"], lam=p["lam"], alpha=p["alpha"], gamma=p["gamma"]))
    pd.DataFrame(chosen).to_csv(os.path.join(OUT, "hybrid_lambdas.csv"), index=False)
    print(f"aggregated {len(files)} E1 tasks -> {OUT}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    if args.run:
        run(args)
    if args.aggregate:
        aggregate(args)


if __name__ == "__main__":
    main()
