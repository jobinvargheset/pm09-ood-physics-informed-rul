"""Build the PM-09 Kaggle notebooks (CPU session, no accelerator) from ../code/pm09.py. Run: python make_notebook.py
Writes pm09_kaggle.ipynb (= session 4) and push_s4/ (notebook + kernel-metadata.json). push_s2/ and push_s3/ are kept as they were run;
their builder is in ../backup_2026-12-13_before_s4/."""
import os, json, nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
script = open(os.path.join(HERE, "..", "code", "pm09.py"), encoding="utf-8").read()

INTRO = """# PM-09: do physics-informed / hybrid RUL models generalise better to unseen N-CMAPSS flight classes?

Pre-registered design: `PREREGISTRATION.md` (fixed 11 Dec 2026); changes: `DEVIATIONS.md`. **Settings:** Accelerator **None (CPU)**, Internet **On** (pip and CmdStan).
Input: dataset **bishals098/nasa-cmapss-2-engine-degradation** (N-CMAPSS; DS01-DS08c are used, DS08d is excluded in advance) **and the results of the earlier sessions**.

This notebook continues the full run: finished work is found in the attached inputs and skipped. No new job starts after 10.0 h, any job still
running at 11.2 h is stopped, the results zip is written as soon as the workers stop, and the analysis runs only when no planned run is missing.
If the last line says INCOMPLETE, attach this notebook's output to the next session."""

INSTALL = """import time; NB_T0 = time.time()          # all time limits count from here
!pip install -q lightgbm baycomp "cmdstanpy>=1.2" scikit-posthocs tabulate h5py
import os, sys, torch, lightgbm, cmdstanpy
print("torch", torch.__version__, "| lightgbm", lightgbm.__version__, "| cmdstanpy", cmdstanpy.__version__,
      "| CPUs", os.cpu_count(), "| CUDA", torch.cuda.is_available())
# CmdStan for the pre-registered hierarchical Bayesian test (DEVIATIONS D1). Downloads and builds 2.36.0: about 3-10 min.
t = time.time(); cmdstanpy.install_cmdstan(version="2.36.0", cores=os.cpu_count() or 4, progress=False)
print("CmdStan", cmdstanpy.cmdstan_version(), f"ready in {time.time()-t:.0f}s")"""

SETTINGS = """# ---- settings ----
QUICK = False          # True = quick pipeline check (numbers meaningless); False = the full pre-registered run
FOLDS = "1,2,3"
MIN_RESUMED = @MIN@      # stop at once if fewer finished runs than this are found in the attached earlier results
MIN_CACHED = @CACHE@       # stop before the analysis if fewer finished Bayesian tests than this can really be reused (DEVIATIONS D5)
GUARD_H = 10.0         # no new job starts after this many hours (the longest job so far took 1.1 h)
HARD_H = 11.2          # anything still running is stopped here (Kaggle cancels at 12 h)
# ------------------
import subprocess, json, glob, shutil, signal
os.environ["PM09_FOLDS"] = FOLDS
if QUICK: os.environ["PM09_QUICK"] = "1"
else: os.environ["PM09_MIN_RESUME"] = str(MIN_RESUMED)
RES = "/kaggle/working/results_quick" if QUICK else "/kaggle/working/results"
WRK = "/tmp/pm09work_quick" if QUICK else "/tmp/pm09work"
ZIP = "results_pm09_quick" if QUICK else "results_pm09"
os.chdir("/kaggle/working")
os.environ["PM09_T0"] = str(NB_T0)
os.environ["PM09_THREADS"] = "1"; os.environ["OMP_NUM_THREADS"] = "1"; os.environ["MKL_NUM_THREADS"] = "1"
SCRIPT = "/kaggle/working/pm09.py"
hours = lambda: (time.time() - NB_T0) / 3600
def save_zip():
    shutil.make_archive(f"/kaggle/working/{ZIP}", "zip", RES); print(f"{hours():.2f} h: wrote {ZIP}.zip", flush=True)
st = subprocess.run([sys.executable, SCRIPT, "--bayes-selftest"])   # compiles both Stan models and tests them
assert st.returncode == 0, "Bayesian self-test FAILED: stop here and tell me"
pr = subprocess.run([sys.executable, SCRIPT, "--prepare"])          # copies earlier results, then reads 9 HDF5 files (~5 min)
assert pr.returncode == 0, "prepare FAILED (earlier results not attached, or a data file is missing): see the message above"
cc = subprocess.run([sys.executable, SCRIPT, "--cache-check", str(MIN_CACHED)]) if not QUICK and MIN_CACHED else None   # one line per test
assert cc is None or cc.returncode == 0, "CACHE CHECK FAILED: the earlier Bayesian fits would be repeated; stop here and tell me"
print(open(f"{RES}/run_log.txt", encoding="utf-8").read()[-5000:])"""

CHECK = """Check the printout: `resume: copied N finished runs` (session 4: 510 runs and 21 tuning files), `cache check: 50 of 60 tests can be reused, 10 to fit`, the table of units per sub-dataset x flight class
(99 units in 9 sub-datasets) and the job count (540). `WARNING: refit A1/A2` in the self-test does not stop the runs, but tell me before the final analysis."""

WORKERS = """def launch(guard_h):
    os.environ["PM09_GUARD_H"] = str(guard_h); os.environ["PM09_T0"] = str(time.time()) if QUICK else os.environ["PM09_T0"]
    n = min(4, max(1, os.cpu_count() or 4))
    procs = [subprocess.Popen([sys.executable, SCRIPT, "--worker", str(k), "--nworkers", str(n)],
                              stdout=open(f"{RES}/stdout_w{k}.txt", "a"), stderr=subprocess.STDOUT) for k in range(n)]
    jobs = json.load(open(f"{RES}/jobs.json")); last = 0
    nt = sum(j["type"] == "tune" for j in jobs); nr = sum(j["type"] == "run" for j in jobs)
    while any(p.poll() is None for p in procs):
        time.sleep(15)
        if time.time() - last > (60 if QUICK else 600):
            last = time.time()
            runs = len(glob.glob(f"{RES}/runs/*/metrics.json")); tuned = len(glob.glob(f"{RES}/tuning/*.json"))
            print(time.strftime("%H:%M"), f"{hours():.2f} h  tuning {tuned}/{nt}  runs {runs}/{nr}", flush=True)
        if hours() > HARD_H:
            print(f"hard limit {HARD_H} h: stopping", sum(p.poll() is None for p in procs), "running jobs (repeated next session)")
            for p in procs:
                if p.poll() is None: p.kill()
            for p in procs: p.wait()

if QUICK:
    launch(0.08)                                   # stage 1: stops after ~5 min (tests the time guard)
    for f in glob.glob(f"{WRK}/claims/*"):         # as on a new Kaggle session: unfinished claims are cleared
        if not f.endswith(".failed"): os.remove(f)
    print("--- stage 2: resume ---")
    subprocess.run([sys.executable, SCRIPT, "--prepare"], check=True)
    launch(GUARD_H)
else:
    launch(GUARD_H)
save_zip()                                         # first thing after the workers stop
print("".join(open(f"{RES}/run_log.txt", encoding="utf-8").readlines()[-15:]))
fails = glob.glob(f"{WRK}/claims/*.failed")
print("FAILED jobs:", [os.path.basename(f) for f in fails] or "none")"""

ANALYSE = """# The analysis starts only when no planned run is missing (exit code 3 = skipped). Finished Bayesian fits are kept in
# results/bayes_cache, so an analysis stopped at the hard limit continues in the next session.
miss = int(subprocess.run([sys.executable, SCRIPT, "--missing"], capture_output=True, text=True, check=True).stdout.split()[-1])
rc = 3
if miss == 0:
    p = subprocess.Popen([sys.executable, SCRIPT, "--analyse"], start_new_session=True)
    try: rc = p.wait(timeout=max(60, (HARD_H - hours()) * 3600))
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL); p.wait(); rc = -1        # also stops the CmdStan chains
    save_zip()
if rc == 0:
    status = "COMPLETE: all runs and the analysis are done"
elif miss:
    status = f"INCOMPLETE: {miss} planned runs missing, analysis not started. Attach this output to the next session"
elif rc == -1:
    status = "INCOMPLETE: all runs done, analysis stopped at the time limit. Attach this output to the next session"
else:
    status = f"ANALYSIS ERROR (exit code {rc}): all runs are saved; send me the log"
open(f"{RES}/SESSION_STATUS.txt", "w").write(status + "\\n"); save_zip()
if rc == 0:
    from IPython.display import Markdown, display
    display(Markdown(open(f"{RES}/SUMMARY.md", encoding="utf-8").read()))
print(f"{hours():.2f} h | {status}")"""


def build(min_resumed, min_cached):
    nb = nbf.v4.new_notebook(); md, co = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    nb.cells = [md(INTRO), co(INSTALL), co("%%writefile /kaggle/working/pm09.py\n" + script),
                co(SETTINGS.replace("@MIN@", str(min_resumed)).replace("@CACHE@", str(min_cached))), md(CHECK), co(WORKERS), co(ANALYSE)]
    for i, c in enumerate(nb.cells):
        c["id"] = f"pm09-{i}"
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["kaggle"] = {"accelerator": "none", "isInternetEnabled": True, "isGpuEnabled": False}
    return nb


def push(s, min_resumed, min_cached, datasets, kernels):
    d = os.path.join(HERE, f"push_s{s}"); os.makedirs(d, exist_ok=True); slug = f"pm09-full-ood-ncmapss-s{s}"
    nbf.write(build(min_resumed, min_cached), os.path.join(d, slug + ".ipynb"))
    meta = dict(id=f"jobinvarghese1/{slug}", title=f"PM09 full OOD NCMAPSS s{s}", code_file=slug + ".ipynb", language="python",
                kernel_type="notebook", is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=True, keywords=[],
                dataset_sources=datasets, kernel_sources=kernels, competition_sources=[], model_sources=[])
    with open(os.path.join(d, "kernel-metadata.json"), "w") as f:
        json.dump(meta, f, indent=1)


DATA, S4 = "bishals098/nasa-cmapss-2-engine-degradation", "jobinvarghese1/pm09-s4-input"
nbf.write(build(510, 50), os.path.join(HERE, "pm09_kaggle.ipynb"))
push(4, 510, 50, [DATA, S4], [])          # all 510 runs and the 50 finished tests come as one small private dataset
print("wrote pm09_kaggle.ipynb, push_s4")
