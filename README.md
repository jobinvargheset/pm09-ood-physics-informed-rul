# Does encoded physical knowledge make remaining-useful-life prediction more reliable on unseen flight classes? A pre-specified stress test on N-CMAPSS

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25420711.svg)](https://doi.org/10.5281/zenodo.25420711)

Code, analysis plan, per-run predictions and result tables. Author: Jobin Varghese (Villa College).

Physics knowledge can enter a prognostic model through its structure, its inputs or its training loss, and better generalisation to unseen operating conditions is one of the expected benefits. This study tests that expectation on N-CMAPSS. Ninety-nine engines from nine sub-datasets (DS01–DS07, DS08a, DS08c) were pooled, and each of the three flight classes (short, medium, long) was held out in turn. An in-distribution control with the same number of training engines was scored on the same test engines. Three physics-informed families were compared with four data-driven models under one tuning budget and ten seeds:

| Family | Model |
|---|---|
| P1, structure | Hybrid: neural surrogate of the engine model + unscented Kalman filter estimating ten health parameters, fed to a CNN |
| P2, inputs | CNN on similarity-law corrected sensor values |
| P3, training constraint | Deep hidden physics model with a CNN encoder |
| Data-driven | LightGBM, CNN, LSTM, Transformer |

## Main result
All 12 primary hierarchical Bayesian tests (baycomp hierarchical model; the analysis plan calls it a signed-rank test) (3 families × 2 references × accuracy and loss of accuracy, region of practical equivalence ±5 %, decision at 0.95) were **inconclusive**. The probability that a physics-informed model was better never exceeded 0.40. This does not show that the groups perform equally. Details are in `results/SUMMARY.md` and the tables.

## Contents
| Path | What it is |
|---|---|
| `PREREGISTRATION.md` | Analysis plan, fixed on 11 December 2026 before any model was run on real data. It was **not** filed in a public registry, so it is best called a pre-specified plan. In this copy the author line was shortened (an acknowledgement and two internal references were removed); nothing else was changed. |
| `DEVIATIONS.md` | Changes to the plan (D1–D6) and notes added after the results were known |
| `code/pm09.py` | Whole experiment: data preparation with SHA-256 checks, splits, physics models, training, tuning, metrics and the Bayesian analysis (`--prepare`, `--worker K --nworkers N`, `--analyse`, `--bayes-selftest`) |
| `code/make_figures.py`, `code/make_figure_design.py` | Figures of the paper, from the saved result tables |
| `code/ram_guard.sh` | Helper used for local smoke tests |
| `kaggle/` | The notebook used for the runs (Kaggle CPU sessions), the script that builds it, and `HOW_TO_RUN.md` |
| `results/runs/` | One folder per run (510): predictions and logs |
| `results/tuning/`, `results/tuning.csv` | Random-search trials (12 per method and fold) |
| `results/table_*.csv`, `results/SUMMARY.md` | Main, gap, Bayesian (with diagnostics), Friedman–Nemenyi, Wilcoxon and per-block tables |
| `results/bayes_cache/` | Saved posterior summaries of the Bayesian tests |
| `results/unit_classes.csv`, `results/splits.csv`, `results/data_manifest.json` | Flight class of each engine, the splits of every fold and seed, and checksums of the data files used |
| `figures/` | Figures of the paper |

Notes:
1. Labels such as PM-04, PM-07 and PM-09 are the author's project names. PM-04 and PM-07 are separate studies on the same public data.
2. The files mention working files that are not part of this release (the manuscript, `RESULTS_SUMMARY.md`) and folders on the author's PC.

## Data
No data are included. N-CMAPSS (Arias Chao et al., 2021, *Data* 6(1):5, https://doi.org/10.3390/data6010005) was read from the public Kaggle copy `bishals098/nasa-cmapss-2-engine-degradation`; `results/data_manifest.json` lists the file checksums. DS08d was excluded in advance.

## Running
See `kaggle/HOW_TO_RUN.md`. In short: `python code/pm09.py --prepare`, then `--worker K --nworkers N` for each worker, then `--analyse`. The full study took about 36 h of CPU training plus 32 h of tuning, summed over runs.

## Licence and citation
MIT licence. Please cite the article (see `CITATION.cff`); the archived version of this code has a Zenodo DOI.
