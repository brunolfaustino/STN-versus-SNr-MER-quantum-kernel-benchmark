# STN versus SNr MER quantum-kernel benchmark

Patient-grouped comparison of classical classifiers and quantum models on intraoperative microelectrode recordings (MER) from the subthalamic nucleus (STN) and the substantia nigra pars reticulata (SNr).

The question is whether fidelity quantum kernels or a variational classifier separate STN from SNr any better than a tuned RBF-SVM, once every split keeps a patient entirely on one side. Design notes and the numbers from each extension are in [`doc/experiment_log.md`](doc/experiment_log.md).

## Data

Medtronic LeadPoint recordings at 24 kHz. The cached table used by every runner is `artifacts/features_mer.parquet` (2,457 STN and 371 SNr recordings, 83 patients). Metadata for those recordings is in `raw_all_stn.feather` and `raw_all_snr.feather`.

The raw waveforms (`raw_all_stn.npz`, `raw_all_snr.npz`) are not in this repository. They exceed GitHub's 100 MB file limit. Place them in the project root only if you need to rebuild the feature cache:

```bash
python -m src.features.mer_features --force
```

Features are computed per recording, with no statistics taken across recordings. Scaling and PCA are fit inside each training fold (`src/features/views.py`).

Locked physiological views, chosen before the quantum runs:

| View | Features |
|---|---|
| phys4 | `log_rms`, `mua_hi_lo_ratio`, `env_beta`, `isi_cv` |
| phys8 | phys4 plus `env_gamma`, `log_tkeo_mean`, `burst_index`, `spectral_entropy` |
| pca4, pca8 | train-only PCA of the full bank |
| full | the full bank, classical models only |

## Models

Outer validation is 5-fold `StratifiedGroupKFold` by patient, seeds 7, 42 and 123. Low-data budgets keep 10, 20 or 40 training patients.

| Family | Models |
|---|---|
| Classical | logistic regression, linear SVM, fixed and nested-CV RBF-SVM, random forest, XGBoost |
| Quantum kernels (E0) | FQK-ZZ and FQK-Pauli, fixed and bandwidth-tuned, plus a 1-RDM projected quantum kernel |
| Extensions (E1) | hybrid quantum–RBF kernel, quantum kernel alignment, matched classical Fourier kernel |
| Variational (E2) | 4-qubit classifier, Z / ZZ / multi-axis encodings, ADAM and SLSQP |
| Portability | the same cells under PennyLane Lightning |

## Layout

```
src/data/            load MER waveforms and metadata
src/features/        per-recording biomarkers and train-only views
src/validation/      patient-grouped splits
src/models/          classical baselines, quantum kernels, VQC
src/kernels/         Qiskit feature maps and kernel evaluation
src/evaluation/      metrics and paired comparisons
experiments/         runners (each task is checkpointed and resumable)
results/             fold tables, summaries, figures
doc/experiment_log.md
tests/
```

## Setup

Use a current Python 3. The runners were executed on Python 3.14.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest
```

Run every command from the project root so `python -m experiments...` resolves.

## Reproduce

Each runner skips tasks whose checkpoint already exists, then `--aggregate` rebuilds the CSV summaries from those checkpoints. `--smoke` runs a single outer split.

```bash
# E0. Classical baselines and quantum kernels.
python -m experiments.run_benchmark --run --aggregate --n-jobs 8

# Same comparison on the Qiskit statevector, plus a timing table.
python -m experiments.run_benchmark --run --timing --backend qiskit --n-jobs 8

# E1. Hybrid kernel, kernel alignment, matched classical control.
python -m experiments.run_extensions --run --aggregate --n-jobs 8

# E2. Variational classifier grid (4 qubits; 8 qubits only if the pre-registered rule fires).
python -m experiments.run_vqc --run --aggregate --n-jobs 8

# PennyLane Lightning cross-check of circuits already reported above.
python -m experiments.run_pennylane_check --all --n-jobs 8

# Figures in results/figures/ from the CSVs already written.
python -m experiments.generate_report_figures
```

Saved outputs:

| Path | Contents |
|---|---|
| `results/raw_fold_results.csv` | one row per model, view, budget, seed and fold |
| `results/summary_stats.csv` | mean and SD across the 15 outer folds |
| `results/paired_comparisons.csv` | paired gaps versus the tuned RBF-SVM |
| `results/figures/` | gap, learning-curve, kernel-geometry and calibration plots |
| `results/extensions/` | E1 tables |
| `results/vqc/` | E2 tables and `stage2_decision.json` |
| `results/pennylane/` | Lightning cross-check |

## Headline result

On the full cohort, bandwidth-tuned fidelity kernels tie the tuned RBF-SVM. A hybrid that mixes the Pauli fidelity kernel with the RBF kernel is the first model here that beats that SVM, by about 0.04 macro-F1 on the 8-qubit views. The variational grid does not. The 15 folds reuse the same patients, so treat the p-values in the log as descriptive. Details, confidence intervals and caveats are in the experiment log.
