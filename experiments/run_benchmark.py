"""Leakage-controlled benchmark runner: classical baselines vs Qiskit quantum kernels.

Usage (from the project root):
    python -m experiments.run_benchmark --run  [--n-jobs 8] [--backend fast|qiskit]
    python -m experiments.run_benchmark --aggregate
    python -m experiments.run_benchmark --timing
    python -m experiments.run_benchmark --run --aggregate --smoke     # 1 split, quick

Task = (view, patient budget, outer seed, outer fold); every task is checkpointed to
results/_tasks/*.pkl so the run can be resumed.
Outputs (results/): raw_fold_results.csv, kernel_geometry.csv,
trajectory_border_errors.csv, summary_stats.csv, paired_comparisons.csv,
qiskit_timing.csv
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
from src.evaluation.metrics import (  # noqa: E402
    classification_metrics, holm_adjust, paired_comparison, trajectory_border_errors,
)
from src.features.mer_features import build_feature_cache, feature_columns  # noqa: E402
from src.features.views import VIEWS, ViewPipeline  # noqa: E402
from src.models.baselines import CLASSICAL_MODELS, fit_predict_classical  # noqa: E402
from src.models.quantum_models import QUANTUM_MODELS, rbf_diagnostics, run_quantum_models  # noqa: E402
from src.validation.splits import LOW_DATA_BUDGETS, outer_splits, subsample_patients  # noqa: E402

RESULTS = os.path.join(DEFAULT_ROOT, "results")
TASK_DIR = os.path.join(RESULTS, "_tasks")
QUBIT_VIEWS = ("phys4", "phys8", "pca4", "pca8")
CLASSICAL_REF = ("rbf_fixed", "rbf_tuned")

# ---- worker globals (populated before fork) ---------------------------------
_G: dict = {}


def _init_globals(backend: str):
    df = build_feature_cache()
    cols = feature_columns(df)
    _G.update(
        df=df, cols=cols, X=df[cols].to_numpy(), y=df["label"].to_numpy(),
        g=df["patient"].to_numpy(), border=ordered_border_trajectories(df),
        backend=backend,
    )


def _task_path(view, budget, seed, fold):
    b = "full" if budget is None else str(budget)
    return os.path.join(TASK_DIR, f"{view}_{b}_{seed}_{fold}.pkl")


def _row(base, model, family, r, m, bt):
    out = dict(base, model=model, family=family, fit_time=r.fit_time, kernel_time=r.kernel_time,
               total_time=r.fit_time + r.kernel_time, params=json.dumps(r.params, default=str), **m)
    if len(bt):
        out["border_mae_mm"] = float(bt["abs_err_mm"].mean())
        out["border_median_mm"] = float(bt["abs_err_mm"].median())
        out["n_border_traj"] = int(len(bt))
    return out


def run_task(task: tuple) -> str:
    view, budget, seed, fold = task
    path = _task_path(view, budget, seed, fold)
    if os.path.exists(path):
        return path
    df, X, y, g, cols = _G["df"], _G["X"], _G["y"], _G["g"], _G["cols"]
    split = next(s for s in _G["splits"] if s.seed == seed and s.fold == fold)
    tr = subsample_patients(df, split.train_idx, budget, seed=seed * 100 + fold)
    te = split.test_idx
    spec = VIEWS[view]
    base = dict(view=view, repr=spec["kind"], d=spec["d"], budget="full" if budget is None else budget,
                seed=seed, fold=fold, n_train=len(tr), n_train_patients=int(df.iloc[tr]["patient"].nunique()),
                n_test=len(te))

    vp = ViewPipeline(view, cols).fit(X[tr])
    Ztr, Zte = vp.transform(X[tr]), vp.transform(X[te])
    ytr, yte, gtr = y[tr], y[te], g[tr]
    meta_te = df.iloc[te]

    rows, traj_rows, geo_rows = [], [], []

    def add(model, family, r):
        m = classification_metrics(yte, r.pred, r.score, r.proba)
        bt = trajectory_border_errors(meta_te, r.proba, _G["border"])
        rows.append(_row(base, model, family, r, m, bt))
        for rec in bt.to_dict("records"):
            traj_rows.append(dict(base, model=model, **rec))

    for name in CLASSICAL_MODELS:
        add(name, "classical", fit_predict_classical(name, Ztr, ytr, gtr, Zte, seed=seed, inner_seed=seed))

    if view in QUBIT_VIEWS:
        Utr, Ute = vp.to_angles(Ztr), vp.to_angles(Zte)
        qres, diag = run_quantum_models(Utr, Ute, ytr, gtr, backend=_G["backend"],
                                        inner_seed=seed, diag_seed=seed)
        for name, r in qres.items():
            add(name, "quantum", r)
        diag.append(rbf_diagnostics(Ztr, ytr, seed=seed))
        for d in diag:
            geo_rows.append(dict(base, **d))

    out = dict(rows=pd.DataFrame(rows), traj=pd.DataFrame(traj_rows), geo=pd.DataFrame(geo_rows))
    os.makedirs(TASK_DIR, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(out, f)
    os.replace(tmp, path)
    return path


def build_tasks(smoke: bool, views, budgets) -> list[tuple]:
    splits = _G["splits"] if not smoke else _G["splits"][:1]
    tasks = []
    for v in views:
        for b in budgets:
            if v == "full" and b is not None:
                continue
            for s in splits:
                tasks.append((v, b, s.seed, s.fold))
    # heavy tasks first (more data), 'full' bank last-ish
    tasks.sort(key=lambda t: (0 if t[1] is None else 1, t[0] != "pca8"))
    return tasks


def run(args):
    _init_globals(args.backend)
    _G["splits"] = outer_splits(_G["df"])
    views = args.views.split(",")
    budgets = [None if b == "full" else int(b) for b in args.budgets.split(",")]
    tasks = build_tasks(args.smoke, views, budgets)
    todo = [t for t in tasks if not os.path.exists(_task_path(*t))]
    print(f"{len(tasks)} tasks, {len(todo)} to run, backend={args.backend}, n_jobs={args.n_jobs}", flush=True)
    t0 = time.time()
    ctx = mp.get_context("fork")
    with ctx.Pool(args.n_jobs) as pool:
        for i, _ in enumerate(pool.imap_unordered(run_task, todo), 1):
            if i % 10 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"  {i}/{len(todo)} done  ({el/60:.1f} min, eta {el/i*(len(todo)-i)/60:.1f} min)", flush=True)


# ---------------------------------------------------------------------------
# Aggregation + paired statistics
# ---------------------------------------------------------------------------
METRICS = ["macro_f1", "bal_acc", "roc_auc", "pr_auc", "brier", "nll", "ece",
           "border_mae_mm", "border_median_mm", "total_time"]


def aggregate(args=None):
    files = sorted(glob.glob(os.path.join(TASK_DIR, "*.pkl")))
    if not files:
        raise SystemExit("no task results found")
    parts = [pickle.load(open(f, "rb")) for f in files]
    raw = pd.concat([p["rows"] for p in parts], ignore_index=True)
    traj = pd.concat([p["traj"] for p in parts if len(p["traj"])], ignore_index=True)
    geo = pd.concat([p["geo"] for p in parts if len(p["geo"])], ignore_index=True)
    os.makedirs(RESULTS, exist_ok=True)
    raw.to_csv(os.path.join(RESULTS, "raw_fold_results.csv"), index=False)
    traj.to_csv(os.path.join(RESULTS, "trajectory_border_errors.csv"), index=False)
    geo.to_csv(os.path.join(RESULTS, "kernel_geometry.csv"), index=False)

    grp = ["view", "budget", "family", "model"]
    agg = raw.groupby(grp)[METRICS].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg["n_folds"] = raw.groupby(grp).size()
    agg.reset_index().to_csv(os.path.join(RESULTS, "summary_stats.csv"), index=False)

    # ---- paired quantum-minus-classical comparisons (matched seed x fold) ----
    comp = []
    for (view, budget), sub in raw.groupby(["view", "budget"]):
        if view not in QUBIT_VIEWS:
            continue
        key = ["seed", "fold"]
        piv = {m: sub.pivot_table(index=key, columns="model", values=m) for m in ("macro_f1", "pr_auc", "bal_acc")}
        # best classical / best quantum chosen per outer split on that metric (Hashmi-style)
        cl_cols = [c for c in piv["macro_f1"].columns if c in CLASSICAL_MODELS]
        qu_cols = [c for c in piv["macro_f1"].columns if c in QUANTUM_MODELS]
        for metric, P in piv.items():
            P = P.copy()
            P["best_classical"] = P[cl_cols].max(axis=1)
            P["best_quantum"] = P[qu_cols].max(axis=1)
            P["best_classical_ref"] = P[list(CLASSICAL_REF)].max(axis=1)
            pairs = [(q, c) for q in qu_cols for c in CLASSICAL_REF]
            pairs += [("best_quantum", "best_classical"), ("best_quantum", "best_classical_ref"),
                      ("best_quantum", "rbf_tuned")]
            rows = []
            for q, c in pairs:
                r = paired_comparison(P[q].to_numpy(), P[c].to_numpy())
                rows.append(dict(view=view, budget=budget, metric=metric, quantum=q, classical=c, **r))
            adj = holm_adjust([r["wilcoxon_p"] for r in rows])
            for r, a in zip(rows, adj):
                r["wilcoxon_p_holm"] = a
            comp.extend(rows)
    pd.DataFrame(comp).to_csv(os.path.join(RESULTS, "paired_comparisons.csv"), index=False)
    print(f"aggregated {len(files)} tasks -> {RESULTS}")


# ---------------------------------------------------------------------------
# Qiskit vs fast-engine timing (runtime accounting)
# ---------------------------------------------------------------------------
def timing(args=None):
    from src.kernels.qiskit_kernels import states

    rng = np.random.default_rng(0)
    rows = []
    for n in (4, 8):
        X = rng.uniform(-np.pi, np.pi, (300, n))
        for fam in ("zz", "pauli"):
            t = time.perf_counter(); states(X, fam, backend="fast"); tf = time.perf_counter() - t
            t = time.perf_counter(); states(X, fam, backend="qiskit"); tq = time.perf_counter() - t
            rows.append(dict(n_qubits=n, family=fam, n_samples=300, fast_ms_per_sample=tf / 300 * 1e3,
                             qiskit_ms_per_sample=tq / 300 * 1e3, speedup=tq / tf))
    df = pd.DataFrame(rows)
    os.makedirs(RESULTS, exist_ok=True)
    df.to_csv(os.path.join(RESULTS, "qiskit_timing.csv"), index=False)
    print(df.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="only the first outer split")
    ap.add_argument("--n-jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--backend", default="fast", choices=["fast", "qiskit"])
    ap.add_argument("--views", default="phys4,phys8,pca4,pca8,full")
    ap.add_argument("--budgets", default="full,10,20,40")
    args = ap.parse_args()
    if args.run:
        run(args)
    if args.aggregate:
        aggregate(args)
    if args.timing:
        timing(args)


if __name__ == "__main__":
    main()
