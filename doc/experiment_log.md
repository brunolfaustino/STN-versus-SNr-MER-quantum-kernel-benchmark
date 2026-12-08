# Experiment log

Append-only record of benchmark extensions beyond the original plan
(`qiskit_mer_stn-snr_benchmark`). Each entry states the decision, why it was
made, and where the code and results live, so later comparisons stay traceable.

## E0 - Original benchmark (baseline, 2026-12-03)

Leakage-controlled patient-grouped benchmark of FQK-ZZ, FQK-Pauli, bandwidth-tuned
FQK and 1-RDM PQK against LR, linear SVM, fixed and nested-CV RBF-SVM, RF and
XGBoost on STN vs SNr MER. 5-fold `StratifiedGroupKFold` by patient x 3 seeds,
views phys4/phys8/pca4/pca8/full, patient budgets 10/20/40/full.

- Code: `src/kernels/qiskit_kernels.py`, `src/models/quantum_models.py`,
  `experiments/run_benchmark.py`.
- Results: `results/raw_fold_results.csv`, `results/paired_comparisons.csv`,
  `results/figures/`.
- Finding: bandwidth-tuned FQK and PQK tie the tuned RBF-SVM (macro-F1 gaps
  between -0.025 and +0.007, CIs crossing zero); fixed feature maps (alpha=1)
  collapse to chance because the Gram matrix concentrates (off-diagonal variance
  drops from 7e-3 at 4 qubits to 8e-5 at 8 qubits). RF/XGBoost stay ahead of
  every kernel. Inner CV always picked the smallest bandwidth, so the grids were
  extended below the plan's values (recorded in `src/models/quantum_models.py`).

## E1 - Kernel hybrids, quantum kernel alignment, matched-classical control (2026-12-03)

Motivation: E0 showed the quantum kernels carry no information the RBF kernel
does not. Three pre-registered follow-ups test whether that changes when the
quantum kernel is (1) mixed with the RBF kernel, (2) trained, or (6) compared
against a classical kernel with the same Fourier geometry. Numbers refer to the
strategy list discussed before implementation.

Scope (fixed before looking at results):
- Same outer splits, same views (phys4/phys8/pca4/pca8), full patient cohort only.
- Strategy 1, hybrid kernel: `K = lam*K_q + (1-lam)*K_RBF` with `lam` in
  {0, 0.25, 0.5, 0.75, 1}, `gamma` in {"scale", 0.1, 1.0} and `C` in
  {0.1, 1, 10}, selected by inner patient-grouped macro-F1. `lam=0` recovers a
  pure RBF, so the selected `lam` is itself a result.
- Strategy 2, QKA: ZZ feature map with trainable per-feature input scales `s`
  and per-term weights `w`, optimised by SPSA (40 iterations, batch of 256
  training rows) to maximise centred kernel-target alignment, then `C` chosen by
  inner CV. Train-only: the test set never enters the alignment objective.
- Strategy 6, matched-classical control: a cosine-similarity kernel on the Fourier
  features `cos(phi)` and `sin(phi)` of every Z and ZZ phase of the bandwidth-scaled
  ZZ feature map, so it has the circuit's frequency spectrum and the same number of
  features but none of its quantum interference. The closed form that would make this
  identical to the fidelity kernel (a product of cosines of phase differences) does
  not hold for this circuit: the initial Hadamard layer conjugates the Pauli terms,
  which was checked numerically and is why the control is a matched-capacity kernel
  rather than an exact reproduction. Same `C` and bandwidth grid and the same inner
  CV as the quantum kernels. If a quantum kernel only ties this control, its result
  is reproducible by a classical kernel of equal capacity.

- Code: `src/models/kernel_extensions.py`, `experiments/run_extensions.py`.
- Tests: `tests/test_kernel_extensions.py`.
- Results: `results/extensions/` (`raw_fold_results.csv`, `summary_stats.csv`,
  `paired_comparisons.csv`, `hybrid_lambdas.csv`). 60 tasks, about 9 minutes.

Findings (full cohort, 15 matched outer folds, macro-F1):

| model | phys4 | phys8 | pca4 | pca8 |
|---|---|---|---|---|
| rbf_tuned | 0.584 | 0.633 | 0.672 | 0.694 |
| matched_zz (strategy 6) | 0.591 | 0.613 | 0.676 | 0.689 |
| qka_zz (strategy 2) | 0.596 | 0.623 | 0.677 | 0.691 |
| hybrid_zz (strategy 1) | 0.595 | 0.667 | 0.699 | 0.728 |
| hybrid_pauli (strategy 1) | 0.585 | 0.669 | 0.694 | 0.735 |

- Strategy 1 is the first result in this project where a quantum kernel beats the
  tuned RBF-SVM. The hybrid Pauli kernel leads by +0.041 on pca8 (95% CI
  [0.031, 0.050], Cohen's d 2.05, Holm-adjusted p 0.002) and +0.036 on phys8
  (d 1.40, p 0.002); the hybrid ZZ kernel by +0.034 on both (p 0.003 and 0.005).
  On the 4-qubit views the gaps shrink to +0.001 and +0.027 and are not
  significant after Holm correction. The same hybrids also beat the
  matched-classical control, by +0.046 to +0.056 on the 8-qubit views.
- The selected mixing weight is informative on its own: lambda = 0.5 in 14 or 15
  of the 15 folds on pca8 and phys8, so the inner CV kept a real share of the
  quantum kernel instead of discarding it. On phys4 it preferred 0.25.
- Strategy 2 did not help. QKA ties the tuned RBF-SVM everywhere (gaps from
  -0.010 to +0.012, all CIs crossing zero). Training the feature map did not
  recover anything the fixed bandwidth-tuned kernel missed.
- Strategy 6 ties the tuned RBF-SVM as well (largest gap -0.020 on phys8, not
  significant). A classical kernel with the ZZ circuit's Fourier spectrum does
  not reproduce the hybrid's gain, which is the check the strategy was built for.

Caveats, in priority order:
- The 15 folds reuse the same 83 patients across 3 seeds, so the p-values overstate
  the evidence. The effect sizes (d about 1.4 to 2.1) are large enough that the
  direction is unlikely to flip, but the p-values should not be quoted as if the
  folds were independent.
- The hybrid has more hyper-parameters than the RBF-SVM (lambda, alpha, gamma and
  C against C and gamma), so part of the gain may be search budget rather than the
  quantum kernel. The matched control and the pure FQK from E0 use the same inner
  CV and do not show the gain, which argues against that explanation but does not
  rule it out.
- Kernel evaluation used the fast NumPy statevector engine, cross-checked against
  Qiskit in E0, not the Qiskit simulator itself.
- This is one dataset and one task. The hybrid win is specific to STN vs SNr with
  these features.

## E2 - Variational classifier grid (registered before the run, 2026-12-04)

Motivation: E0 and E1 compared fidelity kernels. A variational classifier with a
local readout is a different model class, and it is the comparison that those
two experiments left open. The grid below was fixed before any of its results
were computed. COBYLA and SPSA are not in it: on an exact statevector the
gradient is available, and SPSA was already the optimizer of the E1 alignment.

Scope:
- Same 15 outer patient splits as E0 (5-fold `StratifiedGroupKFold` by patient,
  seeds 7, 42 and 123). Views phys4 and pca4 only. Full cohort.
- Circuit, 4 qubits, shallow. Feature map with one repetition, then a TwoLocal
  ansatz with `ry` and `rz` rotations, linear CNOT entanglement and one
  repetition (16 trainable angles, matching Qiskit `TwoLocal`). Readout is the
  Pauli-Z expectation of every qubit. A classical head
  `sigmoid(w · ⟨Z⟩ + b)` maps that vector to a probability. The head is trained
  together with the ansatz.
- Encodings, the only factor that changes the feature map. Features enter as the
  train-only `[-1, 1]` view, with no extra bandwidth parameter:
  - `z`: product Z map, one repetition (Hadamard then `P(2 u_i)`).
  - `zz`: Z plus linear ZZ entanglement, one repetition.
  - `multi`: product of `RX(2 u_i)`, `RY(2 u_i)`, `RZ(2 u_i)` on each qubit, in
    that order, with no entanglement in the encoding. Entanglement comes only
    from the ansatz, which is identical for the three encodings.
- Optimizers, same loss for both: class-weighted binary cross-entropy (positive
  weight = n_STN / n_SNr on the rows being optimized) plus L2 penalty `1e-3` on
  every trainable parameter.
  - ADAM, learning rate 0.02, batch 128, 80 epochs.
  - SLSQP, analytic gradient, 40 iterations.
- Early stopping. One inner patient fold (the first split of a 3-fold
  patient-grouped `StratifiedGroupKFold`, seed equal to the outer seed). The
  kept iterate is the one with the highest inner-validation macro-F1, including
  the initialization as iterate 0. The selected iterate count is then refit on
  the whole outer training set from the same initialization. The refit does not
  look at the inner validation or the test set.
- Classical control, one per encoding: the same feature map with no ansatz, its
  four ⟨Z⟩ expectations, and a class-weighted logistic regression. If a
  variational model only ties this control, the trainable ansatz added nothing
  a linear model could not do with the same readout.
- Reference: tuned RBF-SVM on the same 4 features and the same outer splits.
- Twelve variational cells (3 encodings × 2 optimizers × 2 views) plus the
  controls. All of them are reported. The primary comparison is each
  variational cell against the tuned RBF-SVM and against its own ⟨Z⟩ logistic
  control, Holm-adjusted across that table.

Eight-qubit rule, also fixed now: a cell is stable if its macro-F1 gap over the
tuned RBF-SVM is positive on all three seeds on phys4 and on all three seeds on
pca4. If at least one cell is stable, only the stable cell with the largest mean
gap is repeated at 8 qubits (phys8 and pca8), with its ⟨Z⟩ control and the tuned
RBF-SVM. That repeat reuses the same patients, so it is a sensitivity check on
the selected cell, not an independent confirmation. If no cell is stable, the
8-qubit stage is not run.

- Code: `src/models/vqc.py`, `experiments/run_vqc.py`.
- Tests: `tests/test_vqc.py`.
- Results: `results/vqc/` (`raw_fold_results.csv`, `summary_stats.csv`,
  `paired_comparisons.csv`, `stage2_decision.json`). Stage 1 is 30 tasks and
  took about a minute and a half on 8 workers.

Findings (macro-F1, mean over 15 outer folds):

| model | phys4 | pca4 |
|---|---|---|
| rbf_tuned | 0.584 | 0.672 |
| vqc_z_adam | 0.576 | 0.677 |
| vqc_z_slsqp | 0.548 | 0.663 |
| vqc_multi_adam | 0.555 | 0.650 |
| vqc_multi_slsqp | 0.547 | 0.637 |
| vqc_zz_adam | 0.492 | 0.531 |
| vqc_zz_slsqp | 0.488 | 0.530 |
| zreadout_multi | 0.495 | 0.577 |
| zreadout_z / zreadout_zz | 0.116 | 0.116 |

- No cell met the 8-qubit rule. `stage2_decision.json` records `stable_cell: null`,
  and phys8/pca8 were not run. The closest cell, `vqc_z_adam`, has a mean gap of
  +0.005 on pca4 (95% CI [-0.004, 0.014]) and -0.008 on phys4 (CI [-0.022, 0.007]).
  On phys4 its per-seed gaps are all negative (-0.006, -0.008, -0.010).
- The ZZ encoding is the worst of the three, by 0.09 to 0.14 macro-F1 against the
  tuned RBF-SVM, with every fold negative (Holm p 0.001). Adding ZZ entanglement
  to the encoding hurt this classifier. The product Z encoding is the only one
  that reaches the RBF-SVM, and it ties it rather than beating it.
- ADAM is a little ahead of SLSQP in every encoding, and neither optimizer changes
  the ordering. The selected iterate rarely sat on the budget cap (median 21 to 65
  of the allowed 40 or 80), except that `vqc_zz_adam` on phys4 stopped at a median
  of 4 iterates, so that cell never found a validation improvement to train toward.
- The ⟨Z⟩ logistic control is informative only for the multi-axis encoding
  (0.577 on pca4, 0.495 on phys4). There the ansatz does help: the variational
  model gains +0.05 to +0.07 macro-F1 over that control, and still finishes below
  the tuned RBF-SVM. For the Z and ZZ encodings the control is degenerate. Both
  maps apply only diagonal phase gates after the initial Hadamards, which leave
  every ⟨Z⟩ expectation at 0 (maximum absolute value 1e-16 on random inputs). A
  logistic regression on four constant zeros cannot classify, and its macro-F1 of
  0.116 is that failure. The large gaps against `zreadout_z` and `zreadout_zz`
  therefore say that the ansatz moves the state off the equator, not that the
  variational model beat a serious classical readout. A non-degenerate control for
  those two maps would measure ⟨X⟩ or ⟨Y⟩. That comparison was not pre-registered
  and was not run.
