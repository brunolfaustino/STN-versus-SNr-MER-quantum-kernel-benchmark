"""Publication-style figures from the benchmark CSVs in results/.

    python -m experiments.generate_report_figures
"""
from __future__ import annotations

import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from src.data.load_mer import DEFAULT_ROOT  # noqa: E402

RES = os.path.join(DEFAULT_ROOT, "results")
FIG = os.path.join(RES, "figures")
VIEWS = ["phys4", "phys8", "pca4", "pca8"]
QUANTUM = ["fqk_zz_fixed", "fqk_pauli_fixed", "fqk_zz_bw", "fqk_pauli_bw", "pqk"]
CLASSICAL = ["lr", "lin_svm", "rbf_fixed", "rbf_tuned", "rf", "xgb"]
PAL = dict(zip(CLASSICAL + QUANTUM, sns.color_palette("tab20", 11)))
sns.set_theme(style="whitegrid", context="talk", font_scale=0.7)


def _save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name), dpi=200)
    plt.close(fig)


def fig_gap(comp):
    """Quantum-minus-classical paired gaps vs tuned RBF-SVM (matched outer folds)."""
    for metric in ("macro_f1", "pr_auc"):
        c = comp[(comp.metric == metric) & (comp.budget.astype(str) == "full")
                 & (comp.classical == "rbf_tuned") & comp.quantum.isin(QUANTUM)]
        fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), sharex=True)
        for ax, v in zip(axes, VIEWS):
            s = c[c.view == v].set_index("quantum").reindex(QUANTUM)
            y = np.arange(len(s))
            ax.errorbar(s.mean_gap, y, xerr=[s.mean_gap - s.ci95_lo, s.ci95_hi - s.mean_gap],
                        fmt="o", color="k", capsize=3)
            ax.axvline(0, color="r", lw=1)
            ax.set_yticks(y)
            ax.set_yticklabels(QUANTUM if v == VIEWS[0] else [])
            ax.set_title(v)
            ax.set_xlabel(f"quantum - tuned RBF-SVM ({metric})")
        fig.suptitle("Paired gaps (15 matched outer folds, bootstrap 95% CI)")
        _save(fig, f"gap_{metric}.png")


def fig_models(raw):
    r = raw[raw.budget.astype(str) == "full"]
    fig, axes = plt.subplots(1, 2, figsize=(16, 4.8))
    for ax, metric in zip(axes, ("macro_f1", "pr_auc")):
        m = r[r.view.isin(VIEWS)].groupby(["view", "model"])[metric].mean().unstack()
        m = m.reindex(index=VIEWS, columns=CLASSICAL + QUANTUM)
        m.plot(kind="bar", ax=ax, color=[PAL[c] for c in m.columns], width=0.85)
        ax.set_ylabel(metric)
        ax.set_xlabel("view (4q/8q x physiological/PCA)")
        ax.legend(fontsize=7, ncol=2)
        ax.tick_params(axis="x", rotation=0)
    fig.suptitle("STN vs SNr - patient-grouped CV (full cohort)")
    _save(fig, "models_by_view.png")


def fig_lowdata(raw):
    r = raw[raw.model.isin(["rbf_tuned", "rf", "xgb", "fqk_zz_bw", "fqk_pauli_bw", "pqk"])].copy()
    r["n_patients"] = r["n_train_patients"]
    fig, axes = plt.subplots(2, 4, figsize=(18, 7), sharey="row")
    for j, v in enumerate(VIEWS):
        for i, metric in enumerate(("macro_f1", "pr_auc")):
            ax = axes[i, j]
            s = r[r.view == v]
            sns.lineplot(data=s, x="budget", y=metric, hue="model", marker="o",
                         errorbar=("ci", 95), ax=ax, palette=PAL, hue_order=[m for m in PAL if m in s.model.unique()],
                         sort=False, legend=(i == 0 and j == 3))
            ax.set_title(v)
            ax.set_xlabel("training patients (10/20/40/full)")
    fig.suptitle("Low-data patient budgets (test on unseen patients)")
    _save(fig, "lowdata_learning_curves.png")
    # ordered x axis (budget as categorical string -> reorder)


def fig_geometry(geo):
    g = geo[(geo.budget.astype(str) == "full") & geo.kernel.isin(["fqk_zz", "fqk_pauli", "pqk"])]
    # fidelity kernels vs bandwidth: concentration at 4 vs 8 qubits
    f = g[g.kernel.str.startswith("fqk")]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))
    for ax, (col, ylab) in zip(axes, [("offdiag_mean", "off-diag mean"), ("offdiag_var", "off-diag variance"),
                                      ("eff_rank", "effective rank"), ("kta", "centred KTA")]):
        sns.lineplot(data=f, x="alpha", y=col, hue="kernel", style="d", markers=True, errorbar="sd", ax=ax)
        ax.set_xscale("log")
        if col == "offdiag_var":
            ax.set_yscale("log")
        ax.set_ylabel(ylab)
        ax.set_xlabel("bandwidth alpha")
    fig.suptitle("Fidelity-kernel geometry: exponential concentration (4 vs 8 qubits)")
    _save(fig, "kernel_concentration_fqk.png")

    # KTA / rank per kernel family at each view (best alpha per kernel by mean KTA)
    pq = g[g.kernel == "pqk"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, col in zip(axes, ["offdiag_var", "eff_rank", "kta"]):
        sns.lineplot(data=pq, x="alpha", y=col, hue="gamma", style="d", markers=True, errorbar="sd",
                     palette="viridis", ax=ax)
        ax.set_xscale("log")
        ax.set_xlabel("bandwidth alpha")
    fig.suptitle("Projected quantum kernel geometry (gamma_pqk legend)")
    _save(fig, "kernel_geometry_pqk.png")

    # head-to-head KTA and effective rank with the RBF reference
    ref = geo[(geo.budget.astype(str) == "full") & (geo.kernel == "rbf_scale")]
    best = g.groupby(["view", "seed", "fold", "kernel"], as_index=False).apply(
        lambda d: d.loc[d.kta.idxmax()], include_groups=False).reset_index(drop=True) if len(g) else g
    comb = pd.concat([best.assign(src="best-alpha " + best.kernel), ref.assign(src="rbf (scale)")])
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    for ax, col in zip(axes, ["kta", "eff_rank"]):
        sns.barplot(data=comb, x="view", y=col, hue="src", order=VIEWS, errorbar="sd", ax=ax)
    fig.suptitle("Kernel-target alignment and effective rank (best-KTA alpha per fold vs RBF)")
    _save(fig, "kta_rank_vs_rbf.png")


def fig_calibration_runtime(raw):
    r = raw[(raw.budget.astype(str) == "full") & raw.view.isin(VIEWS)]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    for ax, metric in zip(axes[:2], ("brier", "ece")):
        m = r.groupby(["view", "model"])[metric].mean().unstack().reindex(index=VIEWS, columns=CLASSICAL + QUANTUM)
        m.plot(kind="bar", ax=ax, color=[PAL[c] for c in m.columns], legend=False, width=0.85)
        ax.set_ylabel(metric)
        ax.tick_params(axis="x", rotation=0)
    ref = r[r.model == "rbf_tuned"].groupby("view")["total_time"].mean()
    rr = r[r.model.isin(QUANTUM)].groupby(["view", "model"])["total_time"].mean().unstack()
    ratio = rr.div(ref, axis=0).reindex(index=VIEWS, columns=QUANTUM)
    ratio.plot(kind="bar", ax=axes[2], color=[PAL[c] for c in ratio.columns], width=0.85)
    axes[2].set_ylabel("runtime ratio vs tuned RBF-SVM")
    axes[2].set_yscale("log")
    axes[2].axhline(1, color="k", lw=0.8)
    axes[2].tick_params(axis="x", rotation=0)
    axes[2].legend(fontsize=7)
    fig.suptitle("Calibration (lower is better) and runtime accounting (fast NumPy engine; see qiskit_timing.csv)")
    _save(fig, "calibration_runtime.png")


def fig_border(traj):
    t = traj[(traj.budget.astype(str) == "full") & traj.view.isin(VIEWS + ["full"])]
    t = t[t.model.isin(["rbf_tuned", "rf", "xgb", "fqk_zz_bw", "fqk_pauli_bw", "pqk"])]
    # one error per trajectory & model: average over the 3 seeds
    t = t.groupby(["view", "model", "traj_id"], as_index=False)["abs_err_mm"].mean()
    fig, ax = plt.subplots(figsize=(14, 4.8))
    sns.boxplot(data=t, x="view", y="abs_err_mm", hue="model", order=VIEWS + ["full"],
                showfliers=False, ax=ax, palette=PAL)
    ax.set_ylabel("|estimated - true| STN/SNr border (mm)")
    ax.set_title("Border localisation error on the 231 ordered STN+SNr trajectories")
    ax.legend(fontsize=7, ncol=3)
    _save(fig, "border_error.png")


def main():
    raw = pd.read_csv(os.path.join(RES, "raw_fold_results.csv"))
    raw["budget"] = raw["budget"].astype(str)
    order = {"10": 0, "20": 1, "40": 2, "full": 3}
    raw["budget"] = pd.Categorical(raw["budget"], categories=list(order), ordered=True)
    comp = pd.read_csv(os.path.join(RES, "paired_comparisons.csv"))
    geo = pd.read_csv(os.path.join(RES, "kernel_geometry.csv"))
    traj = pd.read_csv(os.path.join(RES, "trajectory_border_errors.csv"))
    fig_gap(comp)
    fig_models(raw)
    fig_lowdata(raw)
    fig_geometry(geo)
    fig_calibration_runtime(raw)
    fig_border(traj)
    print("figures ->", FIG, sorted(os.listdir(FIG)))


if __name__ == "__main__":
    main()
