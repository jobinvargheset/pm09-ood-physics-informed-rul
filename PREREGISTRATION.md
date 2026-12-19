# PM-09 pre-registration: do physics-informed and hybrid prognostic models generalise better to unseen flight classes than pure deep learning?
Fixed 11 Dec 2026, before any PM-09 data was prepared or any model was run on real data. Local smoke tests on a fake file with the N-CMAPSS layout are excepted, and their numbers are never used. Changes after this date go in `DEVIATIONS.md` with the date and the reason.
Author: Jobin Varghese.

## 1. Claim (one primary question)
Reviews of physics-informed machine learning (PIML) in prognostics and health management state or imply that physics knowledge improves **generalisation beyond the training conditions** (deng2023piml; braun2026piml; karniadakis2021piml). The hybrid model of chao2022hybrid is reported to give "excellent" RUL accuracy for engines flying very dissimilar conditions, but on only 3 test units and one fixed split.

**PM-09 asks:** when a RUL model is trained on engines of some N-CMAPSS **flight classes** and tested on engines of an **unseen flight class**, do the three main PIML families predict RUL more accurately, and lose less accuracy relative to an in-distribution model trained on the same number of engines, than equally tuned pure data-driven models? The three families are physics-informed inputs, hybrid physics-model fusion, and physics-informed losses.

This is a stress test of an existing claim, not a new method. A null or negative result is a valid outcome and will be reported as such.

### Position relative to existing and sibling work (anti-salami)
| Work | What it does | How PM-09 differs |
|---|---|---|
| chao2022hybrid | Hybrid (UKF-calibrated physics model → θ̂, x̂_v) + CNN on N-CMAPSS DS02; 6 train / 3 test units, one split, 5 runs | Leave-one-flight-class-out over ~100 units of 9 sub-datasets, matched in-distribution control, 10 seeds, equal tuning, several PIML families, Bayesian tests |
| xiong2023unseen | **Proposes** a physics-informed data-generation method for RUL under unseen operating conditions (N-CMAPSS) | PM-09 proposes no method. It compares existing PIML families against pure DL under one pre-registered OOD protocol. xiong2023unseen is discussed as related work; its generator is not re-implemented, because no public code was found (checked 11 Dec 2026) |
| deng2023piml, braun2026piml | Reviews; claim or call for evidence on generalisation | PM-09 supplies that evidence for one realistic benchmark |
| **Paper 1** (own; C-MAPSS) | RUL with uncertainty → maintenance-decision rule | No UQ, no decision rule, no C-MAPSS; the question is OOD accuracy of PIML vs DL |
| **PM-04** (series) | Foundation models vs tuned baselines, official in-distribution split, cycle-mean input | No foundation models; OOD splits by flight class; 0.1-Hz within-flight windows; physics-informed models |
| **PM-07** (series) | How evaluation-protocol choices flip RUL model rankings, within each sub-dataset, no physics models | PM-09 holds one protocol fixed. It reuses the Kaggle data source and the uncapped cycle-level RUL target. It does not vary or study the protocol and shares no results table |

## 2. Data
N-CMAPSS (arias2021ncmapss), read on Kaggle from `bishals098/nasa-cmapss-2-engine-degradation`. This is the same copy PM-04 and PM-07 use, with the file names of the NASA PCoE release and the Kaggle licence field "U.S. Government Works". The pooled study uses **9 sub-datasets**: DS01-005, DS02-006, DS03-012, DS04, DS05, DS06, DS07, DS08a-009 and DS08c-008. Development and official-test units are pooled, because PM-09 defines its own unit-wise splits. DS08d-010 is excluded in advance, as in PM-07, because cheng2026cruisebench report that its file cannot be read. The notebook only logs whether it opens. The SHA-256 of every file used is computed on Kaggle (`results/data_manifest.json`).

- **Unit identity:** (sub-dataset, unit number). Units are never split across train, validation and test.
- **Flight class** `Fc` (column 3 of `A`): 1 = short, 2 = medium, 3 = long flights (arias2021ncmapss). One class per unit is expected. If a unit has more than one class, its most frequent class is used and the case is logged. The unit counts per class × sub-dataset are printed by the prepare step **before any model is trained**, and they are not an outcome.
- **Sampling:** the 1-Hz rows are subsampled to **0.1 Hz** (every 10th row), as in chao2022hybrid.
- **Inputs available per row:** scenario descriptors `W` (alt, Mach, TRA, T2), 14 measured sensors `X_s`, virtual sensors `X_v` and true health parameters `T`. `X_v` and `T` are simulator internals: they are **never** inputs at test time, except in the clearly labelled oracle model X1 (§5).
- **Target:** cycle-level RUL from `Y`, in cycles, **not capped** (the same as PM-04 and PM-07).
- **Cycle index** `t` (cycles since the unit's first recorded cycle, divided by 100) is given to **every** method as an extra input, because DeepHPM needs it (§5) and inputs must be equal.

## 3. Splits (unit-wise; independent of the method)
**Leave-one-flight-class-out (LOFCO).** One fold per target class k ∈ {1, 2, 3}.
- Fold k runs only if class k has ≥ 4 units and the other classes together have ≥ 8 units. This rule is fixed now. A fold that fails it is reported as not run.
- **Test units:** the class-k units are split once into two halves, A and B, stratified by sub-dataset, with split seed 20261211. Seeds 0–4 test on half A and seeds 5–9 on half B.
- **OOD condition:** training pool = all units of classes ≠ k. Per seed, 15 % of the pool (≥ 2 units, drawn by seed) is the validation set. Validation units are from the training classes only ("training-domain validation", gulrajani2021domainbed). The rest are training units.
- **ID (in-distribution) control:** training pool = all units except the test half (so the other half of class k is available). Per seed, a random subset of **the same size** as the OOD pool is drawn, and its validation share is drawn in the same way. The ID training set therefore contains class k at about its natural share, with the same number of units, the same test units and the same budget.
- **Interpretation:** fold 2 is interpolation between the shortest and longest flights. Folds 1 and 3 are extrapolation. This is reported descriptively.
- **Seeds:** 10 (0–9) for every fold × condition × method cell. The seed sets the test half, the validation draw, the ID subset, the weight initialisation and the window sampling.

## 4. Representation
- **Windows:** L = 50 rows at 0.1 Hz (500 s), as in chao2022hybrid, taken **inside one flight**. Windows never cross a cycle boundary, and cycles shorter than L are skipped and counted.
- **Training windows** are sampled **cycle-balanced**: a training cycle is drawn uniformly, then a start position inside it. This stops long-flight classes from dominating the training set by window count.
- **Evaluation:** non-overlapping windows (stride L) cover each test cycle. The cycle's prediction is the **mean** of its window predictions. Metrics are computed per cycle, so every flight class is weighted by cycles, not by flight duration.
- **Scaling:** every channel is z-scored with statistics from the run's own training units. The target is RUL/100 during training.

## 5. Methods
All neural models share one training loop (AdamW, batch 256, 200 batches per epoch, ≤ 30 epochs, early stopping with patience 5 on validation cycle-RMSE, MSE loss on RUL/100) and one tuning budget (§6).

**Pure data-driven (D)**: input channels = [W, X_s, t].

| ID | Method | Notes |
|---|---|---|
| D1 | **LightGBM** (ke2017lightgbm) on per-window statistics (mean, SD, last value, slope of every channel) | the classical baseline; ≤ 60,000 cycle-balanced training windows |
| D2 | **1-D CNN** with the architecture family of chao2022hybrid (stacked same-padded Conv1d + ReLU, flatten, dense, linear output) | data-driven baseline of chao2022hybrid |
| D3 | **LSTM** (hochreiter1997lstm), 1–2 layers, last hidden state | |
| D4 | **Transformer encoder** (vaswani2017attention; mo2021transformer for RUL), 1–2 layers, learned positions, mean pooling | the recent sequence-model baseline |

**Physics-informed (P)**: every model uses the D2 CNN backbone, so each one differs from D2 only by its physics ingredient.

| ID | Family (deng2023piml terms) | Method | Faithfulness statement |
|---|---|---|---|
| P1 | **Hybrid physics-model fusion** | **chao2022hybrid hybrid**: CNN on [W, X_s, x̂_s, x̂_v, θ̂, t] | **Documented re-implementation.** No public code (checked 11 Dec 2026), and NASA's C-MAPSS physics model is not openly runnable. chao2022hybrid itself replace the physics model F inside their UKF with a neural surrogate D. We do the same. D is an MLP (W, θ) → (X_s, X_v), trained on simulator rows (W, T, X_s, X_v) of the **surrogate units** (below). Per unit, θ̂ is estimated **causally** by an unscented Kalman filter (wan2000ukf) with a random-walk state, using D's X_s outputs as the measurement model and updating at 0.01 Hz on that unit's own W, X_s. Then x̂_s, x̂_v = D(W, θ̂). θ = all health parameters in `T`. Q, R and the prior are estimated from surrogate-unit data (θ increment variance, surrogate residual variance, first-cycle θ mean and variance) and are not tuned. **Surrogate units** = all units except the current test half. This encodes the hybrid premise that the physics model is valid over the whole flight envelope; the RUL network never sees class-k units in the OOD condition. The surrogate never sees test units. Deviations from the paper: 0.01-Hz UKF updates (compute); all `T` parameters instead of their 3 (the pooled data contain all failure modes) |
| P2 | **Physics-informed inputs** | **Similarity-law corrected parameters** (walsh2004gtp): with θ₂ = T2/518.67 and δ₂ = P2/14.696, temperatures /θ₂, pressures /δ₂, spool speeds /√θ₂, fuel flow /(δ₂√θ₂). CNN on [W, corrected X_s without P2, t] | Standard gas-path performance practice. It removes inlet-condition effects by construction, so it is the PIML ingredient most directly aimed at operating-condition shift |
| P3 | **Physics-informed loss (hidden physics)** | **DeepHPM** (raissi2018hidden; applied to RUL by cofremartel2021deephpm): CNN encoder → latent z; u = MLP(t, z) predicts RUL; hidden-physics MLP N(t, z, u, ∂u/∂z); loss = MSE(u, y) + λ · mean((∂u/∂t − N)²), derivatives by autograd. Prediction = u | **Documented re-implementation** following those two papers. Cofre-Martel et al. used dense networks on C-MAPSS. Here the encoder is the D2 CNN so the backbone matches. Latent size and λ are tuned (§6) |

**Exploratory (not in the primary tests; no own tuning, they reuse P1's configuration):**
- **X1 hybrid-oracle:** CNN on [W, X_s, X_v, T, t] with the *true* simulator virtual sensors and health parameters. This is the ceiling of what perfect physics knowledge could give. It is not deployable.
- **X2 hybrid-strict:** P1 with the surrogate trained on the OOD training classes only, for the OOD condition. It shows how much P1 depends on the physics model covering the unseen regime.

## 6. Equal tuning budget
- Every tuned method (D1–D4, P1–P3) gets **12 random-search trials** (bergstra2012random) **per fold**, on the OOD condition's training/validation split of seed 0.
- Trials are scored on validation cycle-RMSE. That validation set is drawn from the training classes only, so the target class is never used for tuning.
- The best configuration is then fixed for both conditions and all seeds of that fold.
- Search spaces are in `code/pm09.py::SPACES` and are frozen with this document.
- Tuning seconds are reported per method.

## 7. Metrics
- **Primary:** cycle-level **RMSE** on the test units, in the OOD condition.
- **Primary gap:** **G = ln(RMSE_OOD / RMSE_ID)** on the same test units, seed and fold.
- **Secondary:**
  - MAE
  - NASA asymmetric score (saxena2008cmapss)
  - RMSE on the last 30 % of each unit's life
  - prognostic horizon (saxena2010metrics, α = 0.1 × EOL bounds, as a fraction of life)
- **Blocks for statistics:** fold × sub-dataset of the test units. RMSE is computed per block, and blocks with < 2 test units in both halves are merged into a per-fold "other" block (rule fixed now).
- **Compute:** training seconds per run, plus the calibration seconds for P1.

## 8. Statistics (fixed)
1. **Summaries:** per fold × condition × method, mean ± SD over the 10 seeds, with a 95 % percentile-bootstrap CI (10,000 resamples).
2. **Primary test H1 (accuracy under shift):**
   - **Contrast:** each P ∈ {P1, P2, P3} against the **strongest pure data-driven baseline B\***, chosen per fold as the D method with the lowest mean *validation* RMSE in the OOD condition. That validation set is from the training classes only.
   - **Score:** relative OOD RMSE, RMSE_P / RMSE_B\* − 1, per block × seed.
   - **Test:** hierarchical Bayesian signed-rank test (benavoli2017bayes; `baycomp.two_on_multiple`), blocks as data sets and seeds as runs, ROPE = ±5 % relative RMSE.
   - **Decision:** "PIML better" if P(P better) > 0.95; "no practical difference" if P(ROPE) > 0.95; "baseline better" if P(B\* better) > 0.95; otherwise "inconclusive".
   - **Second contrast:** each P against its matched backbone D2 (CNN).
3. **Primary test H2 (robustness):** the same test on the gap G (P vs B\* and P vs D2), with ROPE = ±0.05 (≈ ±5 % in ratio). A method can lose less accuracy while still being worse in absolute terms, so H1 and H2 are reported side by side. The deng2023piml / braun2026piml claim counts as **supported** for a family only if H1 says "PIML better", and as **partly supported** if only H2 does.
4. **Friedman test** + **Nemenyi post-hoc** (demsar2006stats) on OOD RMSE ranks of D1–D4 and P1–P3 over the blocks, with a critical-difference diagram.
5. **Per fold:** Wilcoxon signed-rank over seeds (P vs B\*), Holm-corrected; effect size = Cliff's δ with a bootstrap CI.
6. **Sensitivity:**
   - ROPE ±2 %
   - B\* chosen by test RMSE instead of validation RMSE (labelled as optimistic for the baselines)
   - X1 and X2 versus P1
   - interpolation fold vs extrapolation folds

## 9. Controls and failure handling
- Test units are never used for normalisation, tuning, early stopping or B\* selection. In P1, test units are never used to train the surrogate, and their θ̂ comes from a causal filter on their own W and X_s only.
- Same units, windows, target, budget and cycle index for every method within a fold × condition × seed.
- A run that fails (NaN, error) is retried once with half the learning rate. If it fails again it is logged as failed and **counted**, not dropped.
- If a sub-dataset file cannot be read on Kaggle, it is logged and left out, and a DEVIATIONS entry is written before any results are inspected.

## 10. Compute plan
Kaggle **CPU** sessions only (no GPU quota needed): 4 worker processes, each stopping new jobs after 11 h, and resumable. Expected 2–3 sessions (`kaggle/HOW_TO_RUN.md`). If the measured cost in session 1 shows more than 4 sessions would be needed, seeds stay at 10. A DEVIATIONS entry, written **before looking at any accuracy numbers**, may then cut the training budget (epochs) equally for all methods.

## 11. Outputs
`results/` from Kaggle (runs.csv, tuning.csv, calibration logs, per-run predictions, data_manifest.json, unit_classes.csv, splits.csv, SUMMARY.md), then `RESULTS_SUMMARY.md` here. Code: GitHub `jobinvargheset/pm09-piml-ood-ncmapss` + Zenodo DOI (template `_template_new_paper`).

## 12. Known limitations (stated in advance)
- N-CMAPSS is simulated, and all sub-datasets share one simulator. The flight-class shift is a shift in operating profile, not in engine design or sensors.
- P1 uses a learned surrogate of the physics model, so its quality bounds P1. X1 and X2 bracket this.
- Flight class is confounded with flight length and altitude profile by design. That is the shift being tested.
- Only three PIML families are covered, with one representative each.
- Failure modes differ across sub-datasets, and the pooled training set mixes them.
