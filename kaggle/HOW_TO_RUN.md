# PM-09: how to run on Kaggle (CPU only, no GPU quota needed)

- **Notebook:** `kaggle/pm09_kaggle.ipynb`. It is built from `code/pm09.py` by `kaggle/make_notebook.py`; rebuild it after editing the script.
- **Design:** `PREREGISTRATION.md` (fixed 11 Dec 2026).
- **Changes:** `DEVIATIONS.md`.

PM-09 needs **no GPU**. It runs on Kaggle's free CPU sessions (4 cores, 30 GB RAM, up to 12 h each), so it does not touch the 30 h/week GPU quota that PM-04 and PM-05 use this week. **You can start it now.**

## Before you start (once)
Nothing to join or accept. The only input is the public dataset `bishals098/nasa-cmapss-2-engine-degradation` (N-CMAPSS; licence field "U.S. Government Works"). It is the same one PM-04 and PM-07 use. No pretrained models are downloaded.

## Step 0: quick check (PASSED on Kaggle, 11 Dec 2026)
`QUICK = True` was run as the private kernel `jobinvarghese1/pm09-quick-check-ood-ncmapss` on real files DS01–DS03 (34 units). Output: `../kaggle_output_quick/`.
- **Passed:** 3 calibrations, 7/7 tuning jobs, 17/17 runs, `FAILED jobs: none`. Stage 2 skipped all finished work. The analysis wrote SUMMARY.md and every table and figure.
- **One problem, now fixed:** pystan/httpstan does not load on Kaggle's Python 3.13 image, so the hierarchical Bayesian test had silently fallen back to signed-rank. It now runs on CmdStan via cmdstanpy (DEVIATIONS D1). The notebook installs CmdStan and runs a **Bayesian self-test before any other work**, and stops at once if the self-test fails.
- **Not exercised:** stage 1 finished before its 5-minute guard, so a mid-job stop and the continuation of a partly finished tuning job were not exercised. Skipping finished work was. The local fake-data smoke test exercised neither, because of low RAM on this PC.

## Session 4: start this now (13 Dec 2026)
Sessions 2 and 3 are done. Session 2 finished all 510 runs; session 3 ended INCOMPLETE because it repeated session 2's Bayesian fits (DEVIATIONS D5, now fixed). **50 of the 60 planned tests are finished; 10 are left**, all sensitivity rows against B\* chosen by test RMSE (5 contrasts × 2 ROPEs).
1. Upload `dataset_s4\` as a private dataset (4.9 MB, `jobinvarghese1/pm09-s4-input`: all 510 runs, tuning files and the 50 finished tests). Wait for `ready`.
2. Push `push_s4\` (kernel `jobinvarghese1/pm09-full-ood-ncmapss-s4`, CPU, Internet on). It needs no earlier kernel output.
3. In the first ~25 minutes the log must show `copied 510 finished runs`, `cache check: 50 of 60 tests can be reused, 10 to fit` and `cache check PASSED`. If the check fails, the notebook stops there instead of repeating the fits.
4. After that, one line per test says `cached (session 2)`, `cached (session 3)` or `fitted`.

**Time:** about 1–2 h in total, including 25 min of setup; about 5.5 h if every remaining fit is as slow as the slowest so far. 0 GPU hours. The last line should be `COMPLETE`. The sections on sessions 1–3 below are kept as a record.

## Session 1 (11–12 Dec 2026): cancelled at 11.99 h, results saved
Kernel `jobinvarghese1/pm09-full-ood-ncmapss`, output in `../kaggle_output_full_s1/`. Checked file by file: 21/21 tuning files, 91/510 runs (13 per method), 9 calibration logs, no truncated file, no `errors.txt`. The partial `table_*.csv` files there come from an unfinished analysis: **do not read or use them.**

## Session 2 (done, 12 Dec 2026)
1. **Upload the session 1 results as a private dataset** (0.9 MB). New datasets are private by default; do not add `--public`.
   ```powershell
   C:\venvs\pdm\Scripts\kaggle.exe datasets create -p "<this folder>\dataset_s1"
   ```
2. Wait until `kaggle datasets status jobinvarghese1/pm09-s1-results` says `ready`.
3. **Push `push_s2/`** (kernel `jobinvarghese1/pm09-full-ood-ncmapss-s2`: CPU, Internet on, both datasets attached).
   ```powershell
   C:\venvs\pdm\Scripts\kaggle.exe kernels push -p "<this folder>\push_s2"
   ```
4. **Check the first ~15 minutes of the log:** `Bayesian self-test PASSED`, `resume: copied 91 finished runs, 0 unusable; now 91 runs and 21 tuning files`, and `540 jobs, 112 already done`. If fewer than 91 runs are found, the notebook stops by itself instead of starting over.

**Why a dataset and not `kernel_sources`:** session 1 ended as cancelled, and it is not certain that Kaggle attaches the output of a cancelled version. The dataset avoids the question. The resume step finds the files whether or not Kaggle unpacks the zip.

## Session 3 (done, INCOMPLETE): finish the runs and do the analysis
Push `push_s3/` only after session 2 has ended with status **COMPLETE**. It takes session 2's output through `kernel_sources`, and that output also contains everything from session 1. It stops if it finds fewer than 200 finished runs.
- If session 2 was cancelled or failed, do not push it. Download the output and tell me.
- If session 3 ends with `INCOMPLETE`, a session 4 is needed: same notebook, with session 3's output attached.

## Time limits in the notebook (DEVIATIONS D2)
Counted from the first cell: no new job after **10.0 h**; any job still running is stopped at **11.2 h**; then the zip is written. The analysis starts only if no planned run is missing. The last line of the log is the status: `COMPLETE`, `INCOMPLETE` or `ANALYSIS ERROR`.

## Time (from the session 1 log)
Session 1 used 31.7 CPU-hours for tuning (finished), 0.9 for calibration and 11.2 for the 91 runs.

| Remaining runs (419) | LSTM | Transformer | DeepHPM | X1 | pifeat | P1 hybrid | X2 | CNN | LightGBM | Total |
|---|---|---|---|---|---|---|---|---|---|---|
| CPU-hours | 22.4 | 8.9 | 3.1 | 2.8 | 2.6 | 2.2 | 1.7 | 1.2 | 0.5 | **45.4** |

These are means per fold, condition and method, from only 1–3 runs each; X1 and X2 use P1's times. With the slowest observed times the total is 54 CPU-hours. The 90 exploratory runs are about 4.5 of the 45.

- **Session 2:** 10–11.2 h. It fits about 38–41 CPU-hours, so most of the runs but probably not all.
- **Session 3:** about 1.5–4 h for the last runs, then the analysis. On partial data, one Bayesian fit took 3.5–10.5 min. There are 20–30 different fits, so 1.5–5 h if none has to be repeated. Refits under rule D3 can add several hours. Finished fits are kept, so the analysis can continue in another session.
- **One slot, one after the other.** Splitting by fold would need three slots, and fold 3 alone holds most of the LSTM time.
- **GPU hours:** none.

## What to check while it runs
- **Prepare cell:** it prints a table of units per sub-dataset × flight class (expect about 100 units across 9 sub-datasets, all three classes present), the number of short cycles skipped, and the job count.
- **Folds:** a line `fold k: NOT RUN` means a class has too few units (pre-registered rule). If you see one, or if a file is reported `MISSING`, tell me before running further sessions.
- `data_manifest.json` also records whether DS08d-010 opens. It is excluded either way.

## What to send back
Download **`results_pm09.zip`** from the session whose last line says `COMPLETE`. I then write `RESULTS_SUMMARY.md`.

## What is in `results/`
| File | What |
|---|---|
| `SUMMARY.md` | main table, OOD gap G, B\* per fold, pre-registered Bayesian tests H1/H2, Friedman ranks, Wilcoxon + Cliff's δ, calibration quality, failures, compute |
| `runs.csv`, `runs/<id>/metrics.json`, `runs/<id>/preds.npz` | one row / folder per run (metrics, per-sub-dataset block RMSE, per-cycle predictions) |
| `tuning.csv`, `tuning/*.json` | all 12 trials per fold × method, the chosen configuration, tuning seconds |
| `calib/*.json` | P1 surrogate hold-out R², θ̂ error against the true θ, seconds |
| `table_main.csv`, `table_gap.csv`, `table_blocks.csv`, `table_bayes.csv`, `table_bayes_diag.csv` (every sampler attempt, rule D3), `table_nemenyi.csv`, `table_wilcoxon.csv` | the tables behind SUMMARY.md |
| `fig_id_vs_ood.png`, `fig_cd_diagram.png` | figures |
| `data_manifest.json`, `unit_classes.csv`, `splits.csv` | SHA-256 per file, unit × class table, the split of every fold × seed × condition |
| `bayes_cache/*.json`, `SESSION_STATUS.txt` | finished Bayesian fits (for resuming), status of the session |
| `run_log.txt`, `errors.txt`, `stdout_w*.txt` | logs |

## Checks already done
1. **Kaggle quick check** (real data, 11 Dec 2026): passed, with the one caveat above (Bayesian backend, now fixed).
2. **Local fake-data smoke test** (CPU, 1 thread, 1 process; logs in `logs/`): passed for `--prepare`, P1 calibration and one tuning job per method. The full worker/resume/analysis loop could not run locally because of low RAM; the Kaggle quick check covered it.
3. **Bayesian backend:** with a mocked sampler, the cmdstanpy implementation produced exactly the same Stan input data and the same probabilities as `baycomp.two_on_multiple` (local test, 11 Dec 2026). The real CmdStan sampling is checked by the notebook's self-test at the start of every session.
4. **Bug fixed:** `t.npy` overwrote `T.npy` on case-insensitive file systems. It is now `tcyc.npy`.
5. **Session 2 package** (local, 12 Dec 2026; `torch` and `cmdstanpy` replaced by stubs, nothing trained):
   - The functions that define models, training, splits, tuning space and metrics are identical to the session 1 script. In the calibration, tuning and run jobs only the way files are saved changed.
   - Resume works from the zip and from an unpacked folder. Jobs and splits are identical to session 1. A truncated file is rejected, and the minimum-count stop works.
   - The analysis refuses to start while runs are missing.
   - On a full set of random numbers, all 60 planned contrasts are tested on 23 blocks × 10 seeds. The old code would have tested none (DEVIATIONS D4).
   - The refit order A0 → A1 → A2 → "not converged" and the fit cache work with a mocked sampler. Stan data and probabilities are identical to the session 1 code.
   - **Not tested:** stopping jobs at 11.2 h, stopping the analysis at the limit, and real CmdStan sampling with the A1/A2 settings. The self-test at the start of session 2 checks A1/A2 on synthetic data and only warns if they fail.
6. **Session 4 package** (local, 13 Dec 2026; stand-ins for `torch` and CmdStan):
   - With the packaged zip and the script inside the notebook, resume finds 510 runs and the cache check gives 50 of 60.
   - 50 tests are still reused with a shuffled folder order and 1e-13 noise on the inputs; none if the inputs change by 1e-6 or the rows are permuted.
   - A full analysis fits only the 10 missing tests, samples once per contrast for both ROPEs, and writes all 60 rows. A second analysis fits nothing.
   - **Not tested:** the new reuse code with real CmdStan on Kaggle.
