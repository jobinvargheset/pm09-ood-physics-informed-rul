"""PM-09: do physics-informed / hybrid RUL models generalise better to unseen N-CMAPSS flight classes than pure DL?
Design: ../PREREGISTRATION.md (fixed 11 Dec 2026). Changes: ../DEVIATIONS.md.

One script, run by the Kaggle notebook (kaggle/pm09_kaggle.ipynb, built by kaggle/make_notebook.py). Kaggle CPU only.
  --prepare               find data, build 0.1-Hz row tables + cycle table, checksums, folds, splits, job list, resume copy
  --worker K --nworkers N claim and run jobs (calibration -> tuning -> runs)
  --analyse               pre-registered statistics -> results/SUMMARY.md, tables, figures
  --bayes-selftest        check that the hierarchical Bayesian test runs (cmdstanpy); exit 1 if not

Environment:
  PM09_SMOKE=1   tiny CPU test on a fake file with the N-CMAPSS layout (2 seeds, 2 trials, 2 epochs)
  PM09_QUICK=1   Kaggle quick check on REAL files DS01-DS03 (first runnable fold, seed 0, 1 trial, 2 epochs); separate results_quick/
  PM09_OUT, PM09_WORK, PM09_T0, PM09_GUARD_H (default 11.0), PM09_THREADS (default 1)
  PM09_FOLDS     comma list of folds this session works on (default 1,2,3); lets 3 Kaggle sessions run in parallel
"""
import os, sys, json, glob, math, time, random, argparse, traceback, shutil, hashlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

SMOKE = os.environ.get("PM09_SMOKE") == "1"
QUICK = os.environ.get("PM09_QUICK") == "1"     # Kaggle quick check: REAL files DS01-DS03, 1 fold, 1 seed, 1 trial, 2 epochs
KAGGLE = os.path.isdir("/kaggle/working")
_SFX = "_quick" if QUICK else ""
OUT = os.environ.get("PM09_OUT") or (f"/kaggle/working/results{_SFX}" if KAGGLE else os.path.abspath(f"results{_SFX}"))
WORK = os.environ.get("PM09_WORK") or (f"/tmp/pm09work{_SFX}" if KAGGLE else os.path.abspath(f"work{_SFX}"))
T0 = float(os.environ.get("PM09_T0", time.time()))
GUARD_H = float(os.environ.get("PM09_GUARD_H", "11.0"))
for d in (OUT, f"{OUT}/runs", f"{OUT}/tuning", f"{OUT}/calib", WORK, f"{WORK}/data", f"{WORK}/cache", f"{WORK}/claims"):
    os.makedirs(d, exist_ok=True)

NCM_FILES = {"DS01": "N-CMAPSS_DS01-005.h5", "DS02": "N-CMAPSS_DS02-006.h5", "DS03": "N-CMAPSS_DS03-012.h5",
             "DS04": "N-CMAPSS_DS04.h5", "DS05": "N-CMAPSS_DS05.h5", "DS06": "N-CMAPSS_DS06.h5", "DS07": "N-CMAPSS_DS07.h5",
             "DS08a": "N-CMAPSS_DS08a-009.h5", "DS08c": "N-CMAPSS_DS08c-008.h5"}
EXCLUDED_FILES = {"DS08d": "N-CMAPSS_DS08d-010.h5"}         # excluded in advance (PREREGISTRATION §2); only logged
SUB = 10                         # 1 Hz -> 0.1 Hz
L = 50                           # window length (rows at 0.1 Hz)
UKF_EVERY = 10                   # UKF update every 10th 0.1-Hz row (0.01 Hz)
SPLIT_SEED = 20261211
SEEDS = [0, 5] if SMOKE else [0] if QUICK else list(range(10))      # smoke: one seed per test half
TINY = SMOKE or QUICK
FOLDS = [int(x) for x in os.environ.get("PM09_FOLDS", "1,2,3").split(",")]   # jobs are built only for these folds
CONDS = ["ood", "id"]
N_TRIALS = 2 if SMOKE else 1 if QUICK else 12
MAX_EPOCHS = 2 if TINY else 30
PATIENCE = 5
BATCH = 256
STEPS_PER_EPOCH = 20 if TINY else 200
VAL_WIN_PER_CYCLE = 8            # validation: at most 8 evenly spaced windows per cycle (test: all windows)
LGBM_MAX_WIN = 3000 if TINY else 60000
SUR_ROWS = 20000 if TINY else 300000
SUR_EPOCHS = 3 if TINY else 30
DATA = ["lgbm", "cnn", "lstm", "transformer"]                 # D1-D4
PIML = ["hybrid", "pifeat", "deephpm"]                        # P1-P3
EXPL = ["hybrid_oracle", "hybrid_strict"]                     # X1, X2 (exploratory; reuse hybrid's config)
TUNED = DATA + PIML
METHODS = DATA + PIML + EXPL
CHANNELS = {"lgbm": "raw", "cnn": "raw", "lstm": "raw", "transformer": "raw", "deephpm": "raw",
            "hybrid": "hybrid", "pifeat": "pifeat", "hybrid_oracle": "oracle", "hybrid_strict": "hybrid"}
LR = [3e-4, 1e-3, 3e-3]
CNN_SPACE = dict(n_layers=[2, 3, 4], filters=[10, 20, 30], kernel=[5, 10], dense=[50, 100], lr=LR, wd=[0.0, 1e-4],
                 dropout=[0.0, 0.1])
SPACES = {   # random search, N_TRIALS draws per fold, frozen with the pre-registration
    "lgbm": dict(num_leaves=[15, 31, 63], learning_rate=[0.03, 0.1], min_child_samples=[20, 50, 100],
                 feature_fraction=[0.6, 0.8, 1.0], lambda_l2=[0.0, 1.0]),
    "cnn": CNN_SPACE, "hybrid": CNN_SPACE, "pifeat": CNN_SPACE,
    "lstm": dict(layers=[1, 2], hidden=[32, 64, 128], lr=LR, wd=[0.0, 1e-4], dropout=[0.0, 0.1]),
    "transformer": dict(d=[32, 64], layers=[1, 2], heads=[2, 4], lr=LR, wd=[0.0, 1e-4], dropout=[0.0, 0.1]),
    "deephpm": dict(CNN_SPACE, zdim=[2, 4, 8], hid=[32, 64], lam=[0.01, 0.1, 1.0]),
}
TUNE_OF = {m: m for m in TUNED} | {"hybrid_oracle": "hybrid", "hybrid_strict": "hybrid"}


def log(*a):
    msg = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(f"{OUT}/run_log.txt", "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def save_json(obj, path, **kw):
    """write to a temporary name, then rename: a job stopped at the hard time limit never leaves a truncated file."""
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, **kw)
    os.replace(path + ".tmp", path)


def sha256_file(path, bufsize=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def find_file(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    return hits[0] if hits else None


def dec(a):
    return [x.decode().strip() if isinstance(x, bytes) else str(x).strip() for x in np.asarray(a).ravel()]


# =====================================================================================================
# Fake file with the N-CMAPSS layout (smoke test only)
# =====================================================================================================
XS_NAMES = ["T24", "T30", "T48", "T50", "P15", "P2", "P21", "P24", "Ps30", "P40", "P50", "Nf", "Nc", "Wf"]
T_NAMES = ["fan_eff_mod", "fan_flow_mod", "LPC_eff_mod", "LPC_flow_mod", "HPC_eff_mod", "HPC_flow_mod",
           "HPT_eff_mod", "HPT_flow_mod", "LPT_eff_mod", "LPT_flow_mod"]


def make_fake_ncmapss(path, rng, ids, n_cycles=(18, 30)):
    import h5py
    A_, W_, Xs_, Xv_, T_, Y_ = [], [], [], [], [], []
    Mx = rng.normal(0, 1, (10, 14)); Mv = rng.normal(0, 1, (10, 6))
    for u in ids:
        fc = 1 + (u % 3); eol = rng.randint(*n_cycles); rate = rng.uniform(0.5, 1.5) * np.eye(10)[rng.randint(10)] + 0.2
        for c in range(1, eol + 1):
            n = rng.randint(*{1: (600, 900), 2: (1100, 1500), 3: (2000, 2600)}[fc])
            prof = np.sin(np.linspace(0, np.pi, n)) ** 0.5
            alt = (10000 + 8000 * fc) * prof + rng.normal(0, 200, n)
            mach = 0.3 + 0.15 * fc * prof; tra = 60 + 20 * prof; T2 = 518.67 - 0.0036 * alt + 30 * mach ** 2
            P2 = 14.696 * (1 - 6.9e-6 * alt) ** 5.26 * (1 + 0.2 * mach ** 2) ** 3.5
            th = -0.02 * rate * (c / eol) ** 1.5
            base = np.c_[np.log(T2), np.log(P2), tra / 100.0, mach]
            Xs = np.exp(base @ rng.uniform(0.2, 1.0, (4, 14)) * 0.5 + th @ Mx + rng.normal(0, 0.002, (n, 14))) * 100
            Xs[:, 5] = P2
            Xv = np.exp(base @ rng.uniform(0.2, 1.0, (4, 6)) * 0.5 + th @ Mv) * 10
            A_.append(np.c_[np.full(n, u), np.full(n, c), np.full(n, fc), np.full(n, float(c < 0.4 * eol))])
            W_.append(np.c_[alt, mach, tra, T2]); Xs_.append(Xs); Xv_.append(Xv); T_.append(np.repeat(th[None], n, 0))
            Y_.append(np.full((n, 1), eol - c))
    cat = lambda r: np.vstack(r)
    A, W, Xs, Xv, T, Y = map(cat, (A_, W_, Xs_, Xv_, T_, Y_))
    half = np.isin(A[:, 0], ids[: len(ids) * 2 // 3])
    with h5py.File(path, "w") as f:
        for part, m in (("dev", half), ("test", ~half)):
            f[f"A_{part}"], f[f"W_{part}"], f[f"X_s_{part}"], f[f"X_v_{part}"], f[f"T_{part}"], f[f"Y_{part}"] = \
                A[m], W[m], Xs[m], Xv[m], T[m], Y[m]
        f["A_var"] = np.array([b"unit", b"cycle", b"Fc", b"hs"]); f["W_var"] = np.array([b"alt", b"Mach", b"TRA", b"T2"])
        f["X_s_var"] = np.array([s.encode() for s in XS_NAMES]); f["X_v_var"] = np.array([f"V{i}".encode() for i in range(6)])
        f["T_var"] = np.array([s.encode() for s in T_NAMES])


# =====================================================================================================
# Data preparation: one global 0.1-Hz row table (memory-mapped .npy) + a cycle table + a unit table
# =====================================================================================================
def read_file(ds, path):
    import h5py
    out = []
    with h5py.File(path, "r") as f:
        names = dict(A=dec(f["A_var"][()]), W=dec(f["W_var"][()]), Xs=dec(f["X_s_var"][()]),
                     Xv=dec(f["X_v_var"][()]), T=dec(f["T_var"][()]))
        for part in ("dev", "test"):
            A = f[f"A_{part}"][()][::SUB]
            W = f[f"W_{part}"][()][::SUB].astype(np.float32)
            Xs = f[f"X_s_{part}"][()][::SUB].astype(np.float32)
            Xv = f[f"X_v_{part}"][()][::SUB].astype(np.float32)
            T = f[f"T_{part}"][()][::SUB].astype(np.float32)
            Y = f[f"Y_{part}"][()][::SUB].astype(np.float32).ravel()
            key = A[:, 0].astype(np.int64) * 100000 + A[:, 1].astype(np.int64)
            o = np.argsort(key, kind="stable")
            out.append((part, A[o], W[o], Xs[o], Xv[o], T[o], Y[o]))
    return names, out


def corrected(Xs, W, xs_names, w_names):
    """Similarity-law corrected parameters (walsh2004gtp): theta2 = T2/518.67, delta2 = P2/14.696. P2 itself dropped."""
    th2 = W[:, w_names.index("T2")].astype(np.float64) / 518.67
    de2 = Xs[:, xs_names.index("P2")].astype(np.float64) / 14.696
    cols = []
    for i, n in enumerate(xs_names):
        x = Xs[:, i].astype(np.float64)
        if n == "P2":
            continue
        if n.startswith("T"):
            x = x / th2
        elif n.startswith("P"):
            x = x / de2
        elif n in ("Nf", "Nc"):
            x = x / np.sqrt(th2)
        elif n == "Wf":
            x = x / (de2 * np.sqrt(th2))
        cols.append(x)
    return np.stack(cols, 1).astype(np.float32)


def prepare():
    resume_copy()
    if os.path.exists(f"{WORK}/data/meta.json"):
        log("prepare: data already built in this session"); write_jobs(); return
    manifest = json.load(open(f"{OUT}/data_manifest.json")) if os.path.exists(f"{OUT}/data_manifest.json") else {}
    if SMOKE:
        files = {}
        for i, ds in enumerate(["FAKE1", "FAKE2"]):
            p = f"{WORK}/fake_{ds}.h5"; make_fake_ncmapss(p, np.random.RandomState(i), ids=list(range(1, 10)))
            files[ds] = p
    else:
        files = {}
        for ds, fn in NCM_FILES.items():
            if QUICK and ds not in ("DS01", "DS02", "DS03"):
                continue
            p = find_file(fn)
            if p is None:
                log(f"MISSING {fn}: add dataset bishals098/nasa-cmapss-2-engine-degradation"); continue
            files[ds] = p
        for ds, fn in ({} if QUICK else EXCLUDED_FILES).items():
            p = find_file(fn); ok = None
            if p:
                try:
                    import h5py
                    with h5py.File(p, "r") as f:
                        ok = sorted(f.keys())
                except Exception as e:
                    ok = f"cannot open: {type(e).__name__}: {e}"
            manifest[ds] = dict(file=fn, used=False, reason="excluded in advance (PREREGISTRATION §2)", opens=str(ok))
    cols = {k: [] for k in ("W", "Xs", "Xv", "T", "y", "cyc", "unit")}
    units, names = [], None
    for ds, p in files.items():
        t0 = time.time()
        nm, parts = read_file(ds, p)
        if names is None:
            names = nm
        assert nm["Xs"] == names["Xs"] and nm["T"] == names["T"] and nm["W"] == names["W"], f"{ds}: variable names differ"
        if nm["Xv"] != names["Xv"]:
            raise RuntimeError(f"{ds}: X_v names differ from the first file")
        nrow = 0
        for part, A, W, Xs, Xv, T, Y in parts:
            u_all = A[:, 0].astype(int)
            for u in np.unique(u_all):
                m = u_all == u
                fcs, cnt = np.unique(A[m, 2].astype(int), return_counts=True)
                uid = len(units)
                units.append(dict(uid=uid, ds=ds, unit=int(u), part=part, fc=int(fcs[np.argmax(cnt)]),
                                  fc_mixed=bool(len(fcs) > 1), rows=int(m.sum())))
                for k, a in (("W", W[m]), ("Xs", Xs[m]), ("Xv", Xv[m]), ("T", T[m]), ("y", Y[m]),
                             ("cyc", A[m, 1].astype(np.int32)), ("unit", np.full(m.sum(), uid, np.int32))):
                    cols[k].append(a)
                nrow += int(m.sum())
        info = dict(file=os.path.basename(p), used=True, bytes=os.path.getsize(p), rows_0p1Hz=nrow,
                    source="FAKE (smoke test)" if SMOKE else "kaggle bishals098/nasa-cmapss-2-engine-degradation")
        if not SMOKE and "sha256" not in manifest.get(ds, {}):
            info["sha256"] = sha256_file(p)
        manifest.setdefault(ds, {}).update(info)
        log(f"read {ds}: {nrow} rows at 0.1 Hz, {time.time() - t0:.0f}s")
    arr = {k: np.concatenate(v) for k, v in cols.items()}
    del cols
    arr["pif"] = corrected(arr["Xs"], arr["W"], names["Xs"], names["W"])
    U = pd.DataFrame(units)
    # cycle table
    key = arr["unit"].astype(np.int64) * 100000 + arr["cyc"]
    starts = np.r_[0, np.flatnonzero(np.diff(key) != 0) + 1]
    lens = np.diff(np.r_[starts, len(key)])
    C = pd.DataFrame(dict(start=starts, len=lens, unit=arr["unit"][starts], cyc=arr["cyc"][starts], y=arr["y"][starts]))
    C["first"] = C.groupby("unit")["cyc"].transform("min")
    C["t"] = (C["cyc"] - C["first"]) / 100.0
    C["eol"] = C.groupby("unit")["y"].transform("max") + 1
    C["life"] = 1 - C["y"] / C["eol"]
    C["usable"] = C["len"] >= L
    tcol = np.zeros(len(key), np.float32)
    for s, n, t in zip(C["start"], C["len"], C["t"]):
        tcol[s:s + n] = t
    arr["tcyc"] = tcol          # not "t": T.npy and t.npy would collide on case-insensitive file systems
    for k, a in arr.items():
        np.save(f"{WORK}/data/{k}.npy", np.ascontiguousarray(a))
    C.to_pickle(f"{WORK}/data/cycles.pkl"); U.to_pickle(f"{WORK}/data/units.pkl")
    meta = dict(names=names, rows=int(len(key)), n_units=len(U))
    json.dump(meta, open(f"{WORK}/data/meta.json", "w"))
    U.to_csv(f"{OUT}/unit_classes.csv", index=False)
    tab = pd.crosstab(U["ds"], U["fc"], margins=True)
    log("units per sub-dataset x flight class:\n" + tab.to_string())
    log(f"cycles: {len(C)}, skipped (< {L} rows at 0.1 Hz): {int((~C['usable']).sum())}; units with mixed Fc: "
        f"{int(U['fc_mixed'].sum())}")
    manifest["_summary"] = dict(units=len(U), cycles=len(C), rows=int(len(key)), skipped_cycles=int((~C['usable']).sum()),
                                mixed_fc_units=int(U["fc_mixed"].sum()), names=names,
                                units_per_class=U["fc"].value_counts().sort_index().to_dict())
    json.dump(manifest, open(f"{OUT}/data_manifest.json", "w"), indent=1, default=str)
    write_jobs()


# =====================================================================================================
# Data access
# =====================================================================================================
_D = {}


def D():
    if not _D:
        meta = json.load(open(f"{WORK}/data/meta.json"))
        for k in ("W", "Xs", "Xv", "T", "y", "cyc", "unit", "pif", "tcyc"):
            _D[k] = np.load(f"{WORK}/data/{k}.npy", mmap_mode="r")
        _D["C"] = pd.read_pickle(f"{WORK}/data/cycles.pkl"); _D["U"] = pd.read_pickle(f"{WORK}/data/units.pkl")
        _D["meta"] = meta
    return _D


def folds_ok():
    U = D()["U"]; ok = {}
    for k in FOLDS:
        nk = int((U.fc == k).sum()); no = int((U.fc != k).sum())
        ok[k] = nk >= 4 and no >= 8
    return ok


def halves(k):
    """class-k units -> halves A/B, stratified by sub-dataset, split seed fixed."""
    U = D()["U"]; rng = np.random.RandomState(SPLIT_SEED + k); A, B = [], []
    for ds, g in U[U.fc == k].groupby("ds"):
        ids = list(g.uid); rng.shuffle(ids)
        for u in ids:                       # alternate, always filling the currently smaller half (balances odd counts)
            (A if len(A) <= len(B) else B).append(u)
    if len(B) == 0 or len(A) == 0:      # tiny smoke data guard
        allk = A + B; A, B = allk[: len(allk) // 2], allk[len(allk) // 2:]
    return sorted(A), sorted(B)


def split(k, seed, cond):
    U = D()["U"]; A, B = halves(k); test = A if seed < 5 else B
    rng = np.random.RandomState(1000 * k + seed)
    ood_pool = sorted(U.uid[U.fc != k])
    if cond == "ood":
        pool = list(ood_pool)
    else:
        cand = sorted(set(U.uid) - set(test))
        pool = list(rng.choice(cand, len(ood_pool), replace=False))
    rng.shuffle(pool)
    nv = max(2, int(round(0.15 * len(pool))))
    return sorted(pool[nv:]), sorted(pool[:nv]), list(test)


# =====================================================================================================
# P1: hybrid (chao2022hybrid) - neural surrogate of the physics model + causal UKF calibration per unit
# =====================================================================================================
class MLP(nn.Module):
    def __init__(self, i, o, h=128, n=3, act=nn.SiLU):
        super().__init__(); layers = []
        for _ in range(n):
            layers += [nn.Linear(i, h), act()]; i = h
        layers.append(nn.Linear(i, o)); self.f = nn.Sequential(*layers)

    def forward(self, x):
        return self.f(x)


def calib_path(key):
    return f"{WORK}/cache/calib_{key}.npy"


def calib_job(key):
    """key = env_k{k}_h{A|B} (surrogate units: all but the test half) or strict_k{k} (surrogate units: classes != k)."""
    d = D(); U = d["U"]; C = d["C"]; t0 = time.time()
    mode, k = key.split("_")[0], int(key.split("_")[1][1:])
    if mode == "env":
        Ah, Bh = halves(k); test = Ah if key.endswith("hA") else Bh
        sur_units = sorted(set(U.uid) - set(test))
    else:
        sur_units = sorted(U.uid[U.fc != k])
    rng = np.random.RandomState(7 + k)
    rows = np.flatnonzero(np.isin(d["unit"], sur_units))
    rows = np.sort(rng.choice(rows, min(SUR_ROWS, len(rows)), replace=False))
    W = np.asarray(d["W"][rows], np.float64); T = np.asarray(d["T"][rows], np.float64)
    Y = np.c_[np.asarray(d["Xs"][rows], np.float64), np.asarray(d["Xv"][rows], np.float64)]
    nW, nT, nS = W.shape[1], T.shape[1], d["Xs"].shape[1]
    mw, sw = W.mean(0), W.std(0) + 1e-9; mt, st = T.mean(0), T.std(0) + 1e-9; my, sy = Y.mean(0), Y.std(0) + 1e-9
    X = np.c_[(W - mw) / sw, (T - mt) / st].astype(np.float32); Yn = ((Y - my) / sy).astype(np.float32)
    nho = max(1, len(X) // 10); perm = rng.permutation(len(X)); ho, tr = perm[:nho], perm[nho:]
    torch.manual_seed(k); net = MLP(nW + nT, Y.shape[1]); opt = torch.optim.Adam(net.parameters(), 1e-3)
    Xt, Yt = torch.from_numpy(X), torch.from_numpy(Yn)
    for ep in range(SUR_EPOCHS):
        p = np.random.RandomState(ep).permutation(tr)
        for i in range(0, len(p), 1024):
            b = p[i:i + 1024]; loss = ((net(Xt[b]) - Yt[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        res = (net(Xt[ho]) - Yt[ho]).numpy()
    R = np.diag(np.maximum(res[:, :nS].var(0), 1e-6))
    sur_r2 = 1 - res.var(0).mean()
    # process noise: variance of theta increments at the UKF update rate, in surrogate units (normalised)
    incs, firsts = [], []
    for u in sur_units:
        uc = C[C.unit == u]; r = np.arange(uc.start.min(), uc.start.max() + uc.len.iloc[-1])
        th = (np.asarray(d["T"][r[::UKF_EVERY]], np.float64) - mt) / st
        incs.append(np.diff(th, axis=0)); firsts.append(th[0])
    Q = np.diag(np.maximum(np.vstack(incs).var(0), 1e-8))
    x0 = np.mean(firsts, 0); P0 = np.diag(np.maximum(np.var(firsts, 0), 1e-4))
    # UKF over all units at once (batched); state = normalised theta, random walk; z = normalised X_s
    out = np.zeros((len(d["unit"]), nS + (Y.shape[1] - nS) + nT), np.float16)
    n = nT; lam = 0.0; wm = np.full(2 * n + 1, 1.0 / (2 * (n + lam))); wm[0] = lam / (n + lam); wc = wm.copy()
    uids = list(U.uid); ranges = []
    for u in uids:
        uc = C[C.unit == u]; ranges.append((int(uc.start.min()), int(uc.start.max() + uc.len.iloc[-1])))
    steps = [np.arange(a, b, UKF_EVERY) for a, b in ranges]
    nU = len(uids); maxs = max(len(s) for s in steps)
    x = np.repeat(x0[None], nU, 0); P = np.repeat(P0[None], nU, 0)
    est = [np.zeros((len(s), n), np.float32) for s in steps]
    Wall = np.asarray(d["W"]); Xsall = np.asarray(d["Xs"])
    for j in range(maxs):
        act = np.array([j < len(s) for s in steps]); ia = np.flatnonzero(act)
        r = np.array([steps[i][j] for i in ia])
        Pp = P[ia] + Q
        S = np.linalg.cholesky((n + lam) * Pp + 1e-9 * np.eye(n))
        sig = np.concatenate([x[ia][:, None], x[ia][:, None] + S.transpose(0, 2, 1), x[ia][:, None] - S.transpose(0, 2, 1)], 1)
        wn = ((Wall[r].astype(np.float64) - mw) / sw)
        inp = np.c_[np.repeat(wn, 2 * n + 1, 0), sig.reshape(-1, n)].astype(np.float32)
        with torch.no_grad():
            Z = net(torch.from_numpy(inp)).numpy()[:, :nS].reshape(len(ia), 2 * n + 1, nS).astype(np.float64)
        zm = (wm[None, :, None] * Z).sum(1)
        dz = Z - zm[:, None]; dx = sig - x[ia][:, None]
        Pzz = np.einsum("s,bsi,bsj->bij", wc, dz, dz) + R
        Pxz = np.einsum("s,bsi,bsj->bij", wc, dx, dz)
        K = np.linalg.solve(Pzz.transpose(0, 2, 1), Pxz.transpose(0, 2, 1)).transpose(0, 2, 1)
        z = (Xsall[r].astype(np.float64) - my[:nS]) / sy[:nS]
        x[ia] = x[ia] + np.einsum("bij,bj->bi", K, z - zm)
        P[ia] = Pp - np.einsum("bij,bjk,blk->bil", K, Pzz, K)
        P[ia] = 0.5 * (P[ia] + P[ia].transpose(0, 2, 1))
        for q, i in enumerate(ia):
            est[i][j] = x[i]
    # theta-hat at every row = estimate after the last update at or before that row (causal); then x_hat = D(W, theta-hat)
    for i, (a, b) in enumerate(ranges):
        th = np.repeat(est[i], UKF_EVERY, 0)[: b - a]
        wn = ((Wall[a:b].astype(np.float64) - mw) / sw).astype(np.float32)
        with torch.no_grad():
            yh = net(torch.from_numpy(np.c_[wn, th.astype(np.float32)])).numpy()
        out[a:b] = np.c_[yh, th].astype(np.float16)     # normalised x_hat_s, x_hat_v, theta-hat
    np.save(calib_path(key) + ".tmp.npy", out); os.replace(calib_path(key) + ".tmp.npy", calib_path(key))
    # calibration quality (theta-hat vs true theta, normalised units) - reported, never used for selection
    Tn = (np.asarray(d["T"], np.float64) - mt) / st
    err = np.sqrt(((out[:, -nT:].astype(np.float64) - Tn) ** 2).mean(0))
    rec = dict(key=key, sur_units=len(sur_units), sur_rows=len(rows), surrogate_r2_holdout=float(sur_r2),
               theta_rmse_norm=dict(zip(D()["meta"]["names"]["T"], map(float, err))), seconds=time.time() - t0)
    json.dump(rec, open(f"{OUT}/calib/{key}.json", "w"), indent=1)


_CAL = {}


def get_calib(key):
    if key not in _CAL:
        _CAL.clear(); _CAL[key] = np.load(calib_path(key), mmap_mode="r")
    return _CAL[key]


def calib_key(method, k, seed, cond):
    if CHANNELS[method] != "hybrid":
        return None
    if method == "hybrid_strict" and cond == "ood":
        return f"strict_k{k}"
    return f"env_k{k}_h{'A' if seed < 5 else 'B'}"


# =====================================================================================================
# Windows and features
# =====================================================================================================
def gather(rows, chan, ckey):
    """rows (B, L) global row indices -> (B, L, C) float32 features of channel set `chan`."""
    d = D()
    if chan == "raw":
        parts = [d["W"], d["Xs"]]
    elif chan == "pifeat":
        parts = [d["W"], d["pif"]]
    elif chan == "oracle":
        parts = [d["W"], d["Xs"], d["Xv"], d["T"]]
    else:
        parts = [d["W"], d["Xs"], get_calib(ckey)]
    flat = rows.ravel()
    o = np.concatenate([np.asarray(p[flat], np.float32) for p in parts], 1)
    return o.reshape(rows.shape[0], rows.shape[1], -1)


class Data:
    def __init__(self, method, train, val, test, seed, ckey):
        d = D(); C = d["C"]; self.chan = CHANNELS[method]; self.ckey = ckey
        self.rng = np.random.RandomState(seed)
        self.tr = C[C.unit.isin(train) & C.usable].reset_index(drop=True)
        self.va = C[C.unit.isin(val) & C.usable].reset_index(drop=True)
        self.te = C[C.unit.isin(test) & C.usable].reset_index(drop=True)
        rows, _ = self.sample_rows(min(2000, 50 * len(self.tr)), np.random.RandomState(seed + 99))
        X = gather(rows, self.chan, ckey); X = X.reshape(-1, X.shape[-1])
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        self.C = X.shape[1]

    def sample_rows(self, n, rng):
        ci = rng.randint(0, len(self.tr), n)
        st = self.tr.start.values[ci] + (rng.rand(n) * (self.tr.len.values[ci] - L + 1)).astype(int)
        return st[:, None] + np.arange(L)[None], ci

    def batch(self, n, rng):
        rows, ci = self.sample_rows(n, rng)
        X = (gather(rows, self.chan, self.ckey) - self.mu) / self.sd
        return X.astype(np.float32), self.tr.t.values[ci].astype(np.float32), self.tr.y.values[ci].astype(np.float32)

    def eval_windows(self, cyc, cap=None):
        starts, owner = [], []
        for i, (s, n) in enumerate(zip(cyc.start.values, cyc.len.values)):
            st = np.arange(s, s + n - L + 1, L)
            if cap and len(st) > cap:
                st = st[np.linspace(0, len(st) - 1, cap).astype(int)]
            starts.append(st); owner.append(np.full(len(st), i))
        return np.concatenate(starts), np.concatenate(owner)

    def iter_eval(self, cyc, cap=None, bs=2048):
        st, ow = self.eval_windows(cyc, cap)
        for i in range(0, len(st), bs):
            rows = st[i:i + bs, None] + np.arange(L)[None]
            X = (gather(rows, self.chan, self.ckey) - self.mu) / self.sd
            yield X.astype(np.float32), cyc.t.values[ow[i:i + bs]].astype(np.float32), ow[i:i + bs]


def cycle_mean(pred, owner, n):
    s = np.bincount(owner, pred, n); c = np.bincount(owner, None, n)
    return s / np.maximum(c, 1)


# =====================================================================================================
# Models
# =====================================================================================================
class CNN(nn.Module):        # chao2022hybrid CNN family: same-padded Conv1d stack -> flatten -> dense -> linear
    def __init__(self, C, cfg, out_dim=1, use_t=True):
        super().__init__(); layers = []; c = C
        for i in range(cfg["n_layers"]):
            co = 1 if i == cfg["n_layers"] - 1 else cfg["filters"]
            layers += [nn.Conv1d(c, co, cfg["kernel"], padding="same"), nn.ReLU()]; c = co
        self.conv = nn.Sequential(*layers); self.use_t = use_t
        self.head = nn.Sequential(nn.Dropout(cfg["dropout"]), nn.Linear(L + int(use_t), cfg["dense"]), nn.ReLU(),
                                  nn.Linear(cfg["dense"], out_dim))

    def forward(self, x, t):
        h = self.conv(x.transpose(1, 2)).flatten(1)
        if self.use_t:
            h = torch.cat([h, t[:, None]], 1)
        return self.head(h).squeeze(-1)


class LSTMNet(nn.Module):
    def __init__(self, C, cfg):
        super().__init__()
        self.rnn = nn.LSTM(C, cfg["hidden"], cfg["layers"], batch_first=True, dropout=cfg["dropout"] if cfg["layers"] > 1 else 0)
        self.out = nn.Sequential(nn.Linear(cfg["hidden"] + 1, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x, t):
        h, _ = self.rnn(x)
        return self.out(torch.cat([h[:, -1], t[:, None]], 1)).squeeze(-1)


class TransformerNet(nn.Module):
    def __init__(self, C, cfg):
        super().__init__(); d = cfg["d"]
        self.emb = nn.Linear(C, d); self.pos = nn.Parameter(torch.zeros(1, L, d))
        layer = nn.TransformerEncoderLayer(d, cfg["heads"], 2 * d, cfg["dropout"], batch_first=True)
        self.enc = nn.TransformerEncoder(layer, cfg["layers"])
        self.out = nn.Sequential(nn.Linear(d + 1, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x, t):
        h = self.enc(self.emb(x) + self.pos).mean(1)
        return self.out(torch.cat([h, t[:, None]], 1)).squeeze(-1)


class DeepHPM(nn.Module):
    """raissi2018hidden / cofremartel2021deephpm: u = U(t, z), z = encoder(x); hidden physics u_t = N(t, z, u, u_z)."""
    def __init__(self, C, cfg):
        super().__init__(); zd, h = cfg["zdim"], cfg["hid"]
        self.enc = CNN(C, cfg, out_dim=zd, use_t=False)
        self.U = nn.Sequential(nn.Linear(1 + zd, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, 1))
        self.N = nn.Sequential(nn.Linear(1 + 2 * zd + 1, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, 1))
        self.zd = zd

    def forward(self, x, t):
        z = self.enc(x, t)
        if z.dim() == 1:
            z = z[:, None]
        return self.U(torch.cat([t[:, None], z], 1)).squeeze(-1)

    def physics_residual(self, x, t):
        z = self.enc(x, t)
        if z.dim() == 1:
            z = z[:, None]
        t = t.clone().requires_grad_(True)       # z depends on x only; u_t is the partial derivative w.r.t. t
        u = self.U(torch.cat([t[:, None], z], 1)).squeeze(-1)
        ut, uz = torch.autograd.grad(u.sum(), (t, z), create_graph=True)
        r = ut - self.N(torch.cat([t[:, None], z, u[:, None], uz], 1)).squeeze(-1)
        return u, r


def build(method, C, cfg):
    m = TUNE_OF[method]
    if m in ("cnn", "hybrid", "pifeat"):
        return CNN(C, cfg)
    if m == "lstm":
        return LSTMNet(C, cfg)
    if m == "transformer":
        return TransformerNet(C, cfg)
    if m == "deephpm":
        return DeepHPM(C, cfg)
    raise ValueError(method)


def predict_nn(net, data, cyc, cap=None):
    net.eval(); P, O = [], []
    with torch.no_grad():
        for X, t, ow in data.iter_eval(cyc, cap):
            P.append(net(torch.from_numpy(X), torch.from_numpy(t)).numpy() * 100.0); O.append(ow)
    return cycle_mean(np.concatenate(P), np.concatenate(O), len(cyc))


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))


def train_nn(method, cfg, data, seed, lr_scale=1.0):
    torch.manual_seed(seed); rng = np.random.RandomState(seed)
    net = build(method, data.C, cfg)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"] * lr_scale, weight_decay=cfg["wd"])
    hpm = TUNE_OF[method] == "deephpm"
    best, best_state, bad, ep_done = float("inf"), None, 0, 0
    for ep in range(MAX_EPOCHS):
        net.train()
        for _ in range(STEPS_PER_EPOCH):
            X, t, y = data.batch(BATCH, rng)
            X, t, y = torch.from_numpy(X), torch.from_numpy(t), torch.from_numpy(y) / 100.0
            if hpm:
                u, r = net.physics_residual(X, t); loss = ((u - y) ** 2).mean() + cfg["lam"] * (r ** 2).mean()
            else:
                loss = ((net(X, t) - y) ** 2).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite loss")
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step()
        v = rmse(predict_nn(net, data, data.va, VAL_WIN_PER_CYCLE), data.va.y.values); ep_done = ep + 1
        if v < best - 1e-4:
            best, bad = v, 0; best_state = {k: x.clone() for k, x in net.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    if best_state is None:
        raise FloatingPointError("no finite validation RMSE")
    net.load_state_dict(best_state)
    return net, best, ep_done


def lgbm_feats(X, t):
    n = X.shape[1]; x = np.arange(n) - (n - 1) / 2
    slope = (X * x[None, :, None]).sum(1) / (x ** 2).sum()
    return np.c_[X.mean(1), X.std(1), X[:, -1], slope, t]


def train_lgbm(cfg, data, seed):
    import lightgbm as lgb
    rng = np.random.RandomState(seed)
    X, t, y = data.batch(LGBM_MAX_WIN, rng)
    Fv, ov = [], []
    for Xv, tv, ow in data.iter_eval(data.va, VAL_WIN_PER_CYCLE):
        Fv.append(lgbm_feats(Xv, tv)); ov.append(ow)
    Fv, ov = np.vstack(Fv), np.concatenate(ov)
    m = lgb.LGBMRegressor(n_estimators=50 if TINY else 2000, subsample=0.8, subsample_freq=1, n_jobs=1, random_state=seed,
                          verbose=-1, **cfg)
    m.fit(lgbm_feats(X, t), y, eval_set=[(Fv, data.va.y.values[ov])],
          callbacks=[lgb.early_stopping(50, verbose=False)])
    v = rmse(cycle_mean(m.predict(Fv), ov, len(data.va)), data.va.y.values)
    return m, v, int(m.best_iteration_ or 0)


def predict_lgbm(m, data, cyc):
    P, O = [], []
    for X, t, ow in data.iter_eval(cyc):
        P.append(m.predict(lgbm_feats(X, t))); O.append(ow)
    return cycle_mean(np.concatenate(P), np.concatenate(O), len(cyc))


def fit_predict(method, cfg, train, val, test, seed, ckey, lr_scale=1.0):
    data = Data(method, train, val, test, seed, ckey); t0 = time.time()
    if method == "lgbm":
        m, v, ep = train_lgbm(cfg, data, seed); tt = time.time() - t0; p = predict_lgbm(m, data, data.te)
    else:
        torch.set_num_threads(int(os.environ.get("PM09_THREADS", "1")))
        m, v, ep = train_nn(method, cfg, data, seed, lr_scale); tt = time.time() - t0; p = predict_nn(m, data, data.te)
    return data, p, v, ep, tt


# =====================================================================================================
# Metrics
# =====================================================================================================
def nasa_score(y, p):
    d = np.asarray(p, float) - np.asarray(y, float)
    return float(np.mean(np.where(d < 0, np.exp(-d / 13.0) - 1, np.exp(d / 10.0) - 1)))


def prognostic_horizon(te, p, alpha=0.1):
    """saxena2010metrics: earliest time after which all predictions stay within +-alpha*EOL of the truth; as fraction of life."""
    out = []
    for u, g in te.assign(p=p).groupby("unit"):
        g = g.sort_values("cyc"); ok = np.abs(g.p.values - g.y.values) <= alpha * g.eol.values[0]
        bad = np.flatnonzero(~ok)
        first = 0 if len(bad) == 0 else bad[-1] + 1
        out.append(0.0 if first >= len(g) else 1 - g.life.values[first])
    return float(np.mean(out))


def metrics(te, p):
    U = D()["U"].set_index("uid"); y = te.y.values
    late = te.life.values >= 0.7
    rec = dict(rmse=rmse(y, p), mae=float(np.mean(np.abs(y - p))), nasa=nasa_score(y, p),
               rmse_late=rmse(y[late], p[late]) if late.any() else float("nan"), ph=prognostic_horizon(te, p),
               n_test_cycles=int(len(te)), n_test_units=int(te.unit.nunique()))
    blk = {}
    for ds, g in te.assign(p=p, ds=U.loc[te.unit.values, "ds"].values).groupby("ds"):
        blk[ds] = dict(rmse=rmse(g.y, g.p), units=int(g.unit.nunique()), cycles=int(len(g)))
    rec["blocks"] = blk
    return rec


# =====================================================================================================
# Jobs: calibration, tuning, runs
# =====================================================================================================
def sample_cfg(space, rng):
    return {k: v[rng.randint(len(v))] for k, v in space.items()}


def tune_job(k, method):
    path = f"{OUT}/tuning/k{k}__{method}.json"; part = path + ".partial"
    trials = json.load(open(part)) if os.path.exists(part) else []
    rng = np.random.RandomState(100 + k * 10 + TUNED.index(method))
    cfgs = [sample_cfg(SPACES[method], rng) for _ in range(N_TRIALS)]
    tr, va, te = split(k, 0, "ood"); ckey = calib_key(method, k, 0, "ood")
    for i in range(len(trials), N_TRIALS):
        t0 = time.time()
        try:
            v, ep = _tune_fit(method, cfgs[i], tr, va, ckey)
        except Exception as e:
            v, ep = float("inf"), 0; log(f"trial {i} of k{k} {method} failed: {type(e).__name__}: {e}")
        trials.append(dict(trial=i, cfg=cfgs[i], val_rmse=v, epochs=ep, seconds=time.time() - t0))
        save_json(trials, part)
    best = min(trials, key=lambda r: r["val_rmse"])
    save_json(dict(fold=k, method=method, best=best["cfg"], best_val_rmse=best["val_rmse"], trials=trials,
                   seconds=sum(r["seconds"] for r in trials)), path, indent=1)
    os.remove(part)


def _tune_fit(method, cfg, tr, va, ckey):
    data = Data(method, tr, va, [], 0, ckey)
    if method == "lgbm":
        _, v, ep = train_lgbm(cfg, data, 0)
    else:
        torch.set_num_threads(int(os.environ.get("PM09_THREADS", "1")))
        _, v, ep = train_nn(method, cfg, data, 0)
    return v, ep


def run_job(job):
    k, s, cond, m = job["fold"], job["seed"], job["cond"], job["method"]
    cfg = json.load(open(f"{OUT}/tuning/k{k}__{TUNE_OF[m]}.json"))["best"]
    tr, va, te = split(k, s, cond); ckey = calib_key(m, k, s, cond)
    try:
        data, p, v, ep, tt = fit_predict(m, cfg, tr, va, te, s, ckey)
        retried = False
    except FloatingPointError:
        data, p, v, ep, tt = fit_predict(m, cfg, tr, va, te, s, ckey, lr_scale=0.5); retried = True
    rec = dict(id=job["id"], fold=k, seed=s, half="A" if s < 5 else "B", cond=cond, method=m, val_rmse=v, epochs=ep,
               train_seconds=tt, n_train_units=len(tr), n_val_units=len(va), calib=ckey, retried_half_lr=retried)
    rec.update(metrics(data.te, p))
    od = f"{OUT}/runs/{job['id']}"; os.makedirs(od, exist_ok=True)
    np.savez_compressed(f"{od}/preds.npz", unit=data.te.unit.values, cyc=data.te.cyc.values, y=data.te.y.values, p=p)
    save_json(rec, f"{od}/metrics.json", indent=1)      # written last: its presence means "finished"


def build_jobs():
    ok = folds_ok(); jobs = []
    folds = [k for k in FOLDS if ok[k]]
    if QUICK:
        folds = folds[:1]          # quick check: the first runnable fold only
    for k in folds:
        for h in ("A", "B"):
            jobs.append(dict(id=f"calib__env_k{k}_h{h}", type="calib", key=f"env_k{k}_h{h}", deps=[]))
        jobs.append(dict(id=f"calib__strict_k{k}", type="calib", key=f"strict_k{k}", deps=[]))
    for k in folds:
        for m in TUNED:
            deps = [f"calib__env_k{k}_hA"] if m == "hybrid" else []
            jobs.append(dict(id=f"tune__k{k}__{m}", type="tune", fold=k, method=m, deps=deps))
    for group in (DATA + PIML, EXPL):
        for s in SEEDS:
            for k in folds:
                for cond in CONDS:
                    for m in group:
                        if m == "hybrid_strict" and cond == "id":
                            continue      # X2 differs from P1 only in the OOD condition (ID = P1's run)
                        deps = [f"tune__k{k}__{TUNE_OF[m]}"]
                        ck = calib_key(m, k, s, cond)
                        if ck:
                            deps.append(f"calib__{ck}")
                        jobs.append(dict(id=f"run__k{k}__s{s}__{cond}__{m}", type="run", fold=k, seed=s, cond=cond,
                                         method=m, deps=deps))
    return jobs


def write_jobs():
    jobs = build_jobs(); json.dump(jobs, open(f"{OUT}/jobs.json", "w"))
    rows = []
    for k in sorted({j["fold"] for j in jobs if j["type"] == "run"}) or FOLDS:
        if not folds_ok()[k]:
            log(f"fold {k}: NOT RUN (fewer than 4 class-{k} units or fewer than 8 other units)"); continue
        for s in SEEDS:
            for c in CONDS:
                tr, va, te = split(k, s, c)
                rows.append(dict(fold=k, seed=s, cond=c, train=" ".join(map(str, tr)), val=" ".join(map(str, va)),
                                 test=" ".join(map(str, te))))
    pd.DataFrame(rows).to_csv(f"{OUT}/splits.csv", index=False)
    log(f"{len(jobs)} jobs, {sum(is_done(j, jobs) for j in jobs)} already done")


def is_done(job, jobs=None):
    if job["type"] == "calib":
        if os.path.exists(calib_path(job["key"])):
            return True
        if jobs is not None:      # cache lives in /tmp: a calibration is only needed while a dependent job is pending
            dep = [j for j in jobs if job["id"] in j["deps"]]
            return len(dep) > 0 and all(is_done(j) for j in dep)
        return False
    if job["type"] == "tune":
        return os.path.exists(f"{OUT}/tuning/k{job['fold']}__{job['method']}.json")
    return os.path.exists(f"{OUT}/runs/{job['id']}/metrics.json")


def resume_copy():
    """Copies finished work of earlier sessions from anything attached under /kaggle/input: a kernel output, a dataset
    folder, or a results zip (extracted by Kaggle or not). Unreadable files are skipped, so that work is simply redone."""
    root = os.environ.get("PM09_INPUT", "/kaggle/input")
    if QUICK or not (KAGGLE or "PM09_INPUT" in os.environ):        # the quick check never mixes with the full run
        return
    roots = [root]
    for i, z in enumerate(sorted(glob.glob(f"{root}/**/*pm09*.zip", recursive=True))):
        if "quick" in z:
            continue
        try:
            shutil.unpack_archive(z, f"{WORK}/unz/{i}"); roots.append(f"{WORK}/unz/{i}")
        except Exception as e:
            log(f"resume: cannot open {z}: {type(e).__name__}: {e}")
    find = lambda pat: [f for r in roots for f in sorted(glob.glob(f"{r}/**/{pat}", recursive=True)) if "quick" not in f]
    n = bad = 0
    for src in find("runs/run__*/metrics.json"):
        d = os.path.dirname(src); name = os.path.basename(d); dst = f"{OUT}/runs/{name}"
        if os.path.exists(f"{dst}/metrics.json"):
            continue
        try:
            r = json.load(open(src))
            with np.load(f"{d}/preds.npz") as z:
                assert r["id"] == name and len(z["p"]) == len(z["y"]) == r["n_test_cycles"]
        except Exception as e:
            bad += 1; log(f"resume: {name} is not usable and will be run again ({type(e).__name__}: {e})"); continue
        os.makedirs(dst, exist_ok=True)
        shutil.copy(f"{d}/preds.npz", dst); shutil.copy(src, dst); n += 1
    for sub, pat in (("tuning", "k*__*.json"), ("tuning", "k*__*.json.partial"), ("calib", "*_k*.json"), ("bayes_cache", "*.json")):
        for src in find(f"{sub}/{pat}"):
            dst = f"{OUT}/{sub}/{os.path.basename(src)}"
            if not os.path.exists(dst):
                try:
                    json.load(open(src)); os.makedirs(f"{OUT}/{sub}", exist_ok=True); shutil.copy(src, dst)
                except Exception as e:
                    bad += 1; log(f"resume: skipped unreadable {src}: {type(e).__name__}")
    for src in find("data_manifest.json"):
        if not os.path.exists(f"{OUT}/data_manifest.json"):
            shutil.copy(src, OUT)
    have = len(glob.glob(f"{OUT}/runs/run__*/metrics.json")); tuned = len(glob.glob(f"{OUT}/tuning/*.json"))
    log(f"resume: copied {n} finished runs, {bad} unusable; now {have} runs and {tuned} tuning files")
    need = int(os.environ.get("PM09_MIN_RESUME", "0"))
    if have < need:
        raise SystemExit(f"RESUME FAILED: found {have} finished runs, expected at least {need}. Attach the earlier results and run again.")


def missing_runs():
    """planned runs that are neither finished nor failed twice in this session (failed runs are counted, not dropped: §9)"""
    jobs = json.load(open(f"{OUT}/jobs.json"))
    return [j["id"] for j in jobs if j["type"] == "run" and not is_done(j)
            and not os.path.exists(f"{WORK}/claims/{j['id']}.failed")]


def run_one(job):
    if job["type"] == "calib":
        calib_job(job["key"])
    elif job["type"] == "tune":
        tune_job(job["fold"], job["method"])
    else:
        run_job(job)


def worker(k, n):
    torch.set_num_threads(int(os.environ.get("PM09_THREADS", "1")))
    jobs = json.load(open(f"{OUT}/jobs.json")); byid = {j["id"]: j for j in jobs}
    failed = lambda i: os.path.exists(f"{WORK}/claims/{i}.failed")
    name = f"w{k}"
    while True:
        if (time.time() - T0) / 3600 > GUARD_H:
            log(f"{name}: time guard reached, stopping"); return
        pending = [j for j in jobs if not is_done(j, jobs) and not failed(j["id"])]
        for j in pending:
            if any(failed(d) for d in j["deps"]) and not os.path.exists(f"{WORK}/claims/{j['id']}"):
                open(f"{WORK}/claims/{j['id']}", "w").close(); open(f"{WORK}/claims/{j['id']}.failed", "w").close()
                log(f"{name}: skip {j['id']} (dependency failed)")
        pending = [j for j in pending if not failed(j["id"])]
        if not pending:
            log(f"{name}: no jobs left"); return
        ready = [j for j in pending if all(is_done(byid[d]) for d in j["deps"])]
        claimed = None
        for j in ready:
            try:
                os.close(os.open(f"{WORK}/claims/{j['id']}", os.O_CREAT | os.O_EXCL | os.O_WRONLY)); claimed = j; break
            except FileExistsError:
                continue
        if claimed is None:
            if all(os.path.exists(f"{WORK}/claims/{j['id']}") for j in pending):
                log(f"{name}: remaining jobs are claimed by other workers"); return
            time.sleep(2 if SMOKE else 15); continue
        j = claimed
        for attempt in (1, 2):
            try:
                t0 = time.time(); run_one(j); log(f"{name}: done {j['id']} ({time.time() - t0:.0f}s)"); break
            except Exception as e:
                log(f"{name}: FAILED {j['id']} attempt {attempt}: {type(e).__name__}: {e}")
                with open(f"{OUT}/errors.txt", "a", encoding="utf-8") as f:
                    f.write(f"== {j['id']} attempt {attempt}\n{traceback.format_exc()}\n")
                if attempt == 2:
                    open(f"{WORK}/claims/{j['id']}.failed", "w").close()


# =====================================================================================================
# Analysis (pre-registered, PREREGISTRATION §8)
# =====================================================================================================
def md(df, floatfmt=".4g"):
    try:
        return df.to_markdown(index=False, floatfmt=floatfmt)
    except Exception:
        return df.to_string(index=False)


def boot_ci(x, n=10000, seed=0):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 2:
        return (float("nan"), float("nan"))
    r = np.random.RandomState(seed).choice(x, (n, len(x))).mean(1)
    return float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def cliffs_delta(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(((a[:, None] > b[None]).sum() - (a[:, None] < b[None]).sum()) / (len(a) * len(b)))


def block_table(R):
    """long table: fold, seed, cond, method, block, rmse. Blocks: fold x sub-dataset; small sub-datasets -> 'other'."""
    rows = []
    for _, r in R.iterrows():
        for ds, b in r["blocks"].items():
            rows.append(dict(fold=r.fold, seed=r.seed, half=r.half, cond=r.cond, method=r.method, ds=ds, units=b["units"],
                             rmse=b["rmse"]))
    B = pd.DataFrame(rows)
    if B.empty:
        return B
    small = B.groupby(["fold", "half", "ds"]).units.max().unstack("half").fillna(0)
    small = small[(small < 2).all(1)].index if len(small.columns) else []
    merge = set(map(tuple, small))
    B["block"] = [f"k{f}_{'other' if (f, d) in merge else d}" for f, d in zip(B.fold, B.ds)]
    # re-pool merged blocks from the cycle predictions
    if merge:
        keep = B[~B.block.str.endswith("_other")]
        pooled = []
        for _, r in R.iterrows():
            z = np.load(f"{OUT}/runs/{r['id']}/preds.npz"); U = D()["U"].set_index("uid")
            ds_of = U.loc[z["unit"], "ds"].values
            m = np.array([(r.fold, d) in merge for d in ds_of])
            if m.any():
                pooled.append(dict(fold=r.fold, seed=r.seed, half=r.half, cond=r.cond, method=r.method, ds="other",
                                   units=int(len(set(z["unit"][m]))), rmse=rmse(z["y"][m], z["p"][m]),
                                   block=f"k{r.fold}_other"))
        B = pd.concat([keep, pd.DataFrame(pooled)], ignore_index=True)
    return B


RULE = dict(rhat=1.01, ess=1000, div=0.001)          # DEVIATIONS D3, fixed 12 Dec 2026 before any final result
ATTEMPTS = {"A0": dict(iter_warmup=1000), "A1": dict(iter_warmup=2000, adapt_delta=0.99, max_treedepth=12),
            "A2": dict(iter_warmup=2000, adapt_delta=0.99, max_treedepth=12)}        # A2 = non-centred delta
_FIT = {}                                            # draws of the current data set, per attempt (the ROPE does not enter the model)
BAYES_LOG = []
DRY = False                                          # True: --cache-check only counts the reusable fits


def cache_file(name, rope, att):
    """DEVIATIONS D5: fits are stored under the contrast's name and ROPE, not under a hash of the input numbers."""
    import re
    slug = re.sub(r"[^A-Za-z0-9]+", "_", name.replace("*", "star")).strip("_")
    return f"{OUT}/bayes_cache/{slug}__rope{rope}__{att}.json"


def cache_load(name, rope, att, x):
    """A stored fit is reused only if its stored inputs equal the present ones up to floating-point noise (1e-9)."""
    cp = cache_file(name, rope, att)
    if not name or not os.path.exists(cp):
        return None
    r = json.load(open(cp)); x0 = np.array(r["x"], float)
    if r["name"] != name or r["rope"] != rope or x0.shape != x.shape or not np.allclose(x0, x, rtol=0, atol=1e-9):
        log(f"cache: {os.path.basename(cp)} does not belong to the present inputs and is ignored"); return None
    return r


def stan_file(noncentred):
    """the Stan file shipped with baycomp; A2 only rewrites delta = delta0 + std0 * z, z ~ student_t(nu, 0, 1)."""
    import baycomp
    src = os.path.join(os.path.dirname(baycomp.__file__), "hierarchical-t-test.stan")
    sdir = os.path.join(WORK, "stan"); os.makedirs(sdir, exist_ok=True)
    dst = os.path.join(sdir, "hier_noncentred.stan" if noncentred else "hierarchical-t-test.stan")
    if not os.path.exists(dst):
        code = open(src, encoding="utf-8").read()
        if noncentred:
            for a, b in (("    vector[q] delta;\n", "    vector[q] z_delta;\n"),
                         ("    real<lower=1> nu ;\n", "    real<lower=1> nu ;\n    vector[q] delta;\n"),
                         ("    nu = nuMinusOne + 1 ;\n", "    nu = nuMinusOne + 1 ;\n    delta = delta0 + std0 * z_delta;\n"),
                         ("    delta ~ student_t(nu, delta0, std0);\n", "    z_delta ~ student_t(nu, 0, 1);\n")):
                assert code.count(a) == 1, f"Stan file changed: {a!r}"
                code = code.replace(a, b)
        with open(dst, "w", encoding="utf-8") as f:
            f.write(code)
    return dst


def _rank_z(x):
    from scipy import stats
    return stats.norm.ppf((stats.rankdata(x).reshape(x.shape) - 0.375) / (x.size + 0.25))


def _split(x):
    h = x.shape[1] // 2
    return np.concatenate([x[:, :h], x[:, -h:]])


def _rhat(x):
    n = x.shape[1]; W = x.var(1, ddof=1).mean(); B = n * x.mean(1).var(ddof=1)
    return float(np.sqrt(((n - 1) / n * W + B / n) / W))


def _ess(x):
    """effective sample size, Vehtari et al. (2021): FFT autocovariance, Geyer initial monotone sequence. x: (chains, draws)"""
    m, n = x.shape; nf = 2 ** int(np.ceil(np.log2(2 * n))); ac = np.zeros(n)
    for c in x:
        f = np.fft.rfft(c - c.mean(), nf); ac += np.fft.irfft(f * np.conj(f), nf)[:n] / n / m
    W = ac[0] * n / (n - 1); vp = W * (n - 1) / n + x.mean(1).var(ddof=1)
    if not vp > 0:
        return float("nan")
    rho = 1 - (W - ac * n / (n - 1)) / vp; rho[0] = 1
    pair = rho[: n // 2 * 2].reshape(-1, 2).sum(1); neg = np.flatnonzero(pair < 0)
    pair = np.minimum.accumulate(pair[: neg[0] if len(neg) else len(pair)])
    return float(m * n / max(2 * pair.sum() - 1, 1 / np.log10(m * n)))


def diagnostics(d):
    """d: dict of (chains, draws) arrays -> worst R-hat / ESS over delta0, std0, nu and the worst chain's divergence share."""
    rh, es = [], []
    for k in ("delta0", "std0", "nu"):
        x = _split(d[k]); z = _rank_z(x); lo, hi = np.quantile(x, [0.05, 0.95])
        rh.append(max(_rhat(z), _rhat(_rank_z(np.abs(x - np.median(x))))))
        es.append(min(_ess(z), _ess((x <= lo).astype(float)), _ess((x <= hi).astype(float))))
    div = d["divergent__"].mean(1)
    r = dict(rhat=float(max(rh)), ess=float(min(es)), div_max_chain=float(div.max()), div_all=float(div.mean()))
    r["converged"] = bool(r["rhat"] <= RULE["rhat"] and r["ess"] >= RULE["ess"] and r["div_max_chain"] <= RULE["div"])
    return r


def stan_fit(data, att, nsamples, chains, seed):
    import cmdstanpy
    key = json.dumps([data, nsamples, chains, seed], sort_keys=True)
    if _FIT.get("key") != key:
        _FIT.clear(); _FIT["key"] = key
    if att in _FIT:                    # second ROPE of the same contrast: same data and seed, so the same draws
        return _FIT[att]
    tmp = os.path.join(WORK, "stan_out"); shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
    model = cmdstanpy.CmdStanModel(stan_file=stan_file(att == "A2"))
    fit = model.sample(data=data, chains=chains, iter_sampling=nsamples, seed=seed, output_dir=tmp,
                       show_progress=False, show_console=False, **ATTEMPTS[att])
    arr = fit.draws(concat_chains=False); col = list(fit.column_names)          # (draws, chains, columns)
    d = {k: np.array(arr[:, :, col.index(k)]).T for k in ("delta0", "std0", "nu", "divergent__")}
    _FIT[att] = d
    return d


def hier_cmdstan(x, y, rope, nsamples=50000, chains=4, seed=0, attempts=("A0", "A1", "A2"), name=""):
    """benavoli2017bayes / Corani et al. 2017 hierarchical t-test, exactly as baycomp 1.0.3 HierarchicalTest
    (same Stan file shipped with baycomp, same scaling, data preparation with runs=1, same priors, same
    probability rule), but sampled with CmdStan through cmdstanpy instead of pystan/httpstan, whose compiled
    models fail to load on Kaggle's Python 3.13 image (undefined symbol _PyThreadState_UncheckedGet).
    Convergence rule and refits: DEVIATIONS D3. Returns the list of attempts; the last one is used if it converged.
    p = (p_left, p_rope, p_right), left = x better."""
    from scipy import stats
    rs = np.random.RandomState(seed); x_in, rope_in = np.array(x, float), rope
    diff = np.asarray(y, float) - np.asarray(x, float)           # baycomp: scaled_data
    std_diff = np.mean(np.std(diff, axis=1))
    rope, diff = rope / std_diff, diff / std_diff
    q, ns = diff.shape; nfolds = ns / 1                             # runs = 1
    h = ns // 2
    for row in diff:                                                # baycomp: zero-variance guard
        if np.var(row) == 0:
            row[:h] = rs.uniform(-rope, rope, h); row[h:] = -row[:h]
    std_within = np.mean(np.std(diff, axis=1)); std_among = np.std(np.mean(diff, axis=1)) if q > 1 else std_within
    mx = np.max(np.abs(diff))
    data = dict(x=diff.tolist(), Nsamples=int(ns), q=int(q), rho=1 / nfolds, deltaLow=-mx, deltaHi=mx,
                lowerAlpha=1, upperAlpha=2, lowerBeta=0.01, upperBeta=0.1,
                stdLow=0, stdHi=std_within * 1000, std0Low=0, std0Hi=std_among * 1000)
    res, err, src = [], None, []
    for att in attempts:
        r = cache_load(name, rope_in, att, x_in)                     # a stopped analysis continues in the next session
        if r is not None:
            src.append(f"{att} cached ({r.get('source', 'this run')})")
        else:
            if DRY:
                src.append(f"{att} to fit"); break
            src.append(f"{att} fitted")
            t0 = time.time()
            try:
                d = stan_fit(data, att, nsamples, chains, seed)
            except Exception as e:
                err = e; log(f"Bayesian fit {att} stopped with an error: {type(e).__name__}: {str(e)[:300]}")
                res.append(dict(attempt=att, p=[float("nan")] * 3, rhat=float("nan"), ess=float("nan"), div_max_chain=float("nan"),
                                div_all=float("nan"), converged=False, seconds=time.time() - t0)); continue
            mu, sd, nu = d["delta0"].ravel(), d["std0"].ravel(), d["nu"].ravel()
            smp = np.empty((len(nu), 3))
            smp[:, 2] = 1 - stats.t.cdf(rope, nu, mu, sd)
            smp[:, 0] = stats.t.cdf(-rope, nu, mu, sd)
            smp[:, 1] = 1 - smp[:, 0] - smp[:, 2]
            p = np.bincount(np.argmax(smp, axis=1), minlength=3) / len(smp)       # baycomp: Posterior.probs
            r = dict(attempt=att, p=list(map(float, p)), **diagnostics(d), seconds=time.time() - t0)
            if name:
                os.makedirs(f"{OUT}/bayes_cache", exist_ok=True)
                save_json(dict(r, name=name, rope=rope_in, x=x_in.tolist(), source="session 4"), cache_file(name, rope_in, att))
        res.append(r)
        if r["converged"]:
            break
    if name:
        log(f"test {name} | ROPE {rope_in}: " + ", ".join(src))
    if DRY:
        return "to fit" not in src[-1]
    if all(np.isnan(r["div_all"]) for r in res):
        raise RuntimeError(f"CmdStan could not run any attempt: {err}")
    return res


def bayes(X, Y, rope, name=""):
    """X, Y: (blocks, seeds); X = -score of the PIML model (higher = better), Y = 0 -> 'left' = PIML better.
    Returns (p, test used, converged). Order: hierarchical via cmdstanpy (DEVIATIONS D1, refits D3) -> hierarchical via
    baycomp/pystan -> signed-rank fallback; the last two only if CmdStan itself cannot run."""
    if DRY:
        BAYES_LOG.append(hier_cmdstan(X, Y, rope, name=name)); return (float("nan"),) * 3, "cache check", False
    try:
        res = hier_cmdstan(X, Y, rope, name=name)
        BAYES_LOG.extend(dict(contrast=name, rope=rope, attempt=r["attempt"], converged=r["converged"], rhat=r["rhat"], ess=r["ess"],
                              div_max_chain=r["div_max_chain"], div_all=r["div_all"], p_piml_better=r["p"][0], p_rope=r["p"][1],
                              p_baseline_better=r["p"][2], seconds=r["seconds"]) for r in res)
        ok = res[-1]["converged"]
        u = res[-1] if ok else min((r for r in res if np.isfinite(r["div_all"])), key=lambda r: r["div_all"])
        return tuple(u["p"]), (f"hierarchical (cmdstanpy {u['attempt']}; R-hat {u['rhat']:.3f}, ESS {u['ess']:.0f}, "
                               f"div {100 * u['div_max_chain']:.2f} %)"), ok
    except Exception as e:
        log(f"cmdstanpy hierarchical test failed: {type(e).__name__}: {e}")
    try:
        import baycomp
        try:
            p = baycomp.two_on_multiple(X, Y, rope=rope, runs=1); used = "hierarchical (baycomp/pystan)"
        except Exception:
            p = baycomp.two_on_multiple(X.mean(1), Y.mean(1), rope=rope); used = "signed-rank (fallback)"
        return tuple(map(float, p)), used, True
    except Exception as e:
        return (float("nan"),) * 3, f"failed: {e}", False


def bayes_selftest():
    """Run at the start of a Kaggle session so a broken backend shows up in minutes, not after the runs."""
    rs = np.random.RandomState(1)
    X = rs.normal(0.10, 0.05, (6, 10)); Y = np.zeros_like(X)          # clearly 'left' better by 10 % with ROPE 5 %
    ok = False; p0 = None
    for att in ATTEMPTS:       # A0 must work; A1/A2 are the D3 refits and must give the same answer (warning only)
        try:
            r = hier_cmdstan(X, Y, 0.05, attempts=(att,))[0]
            log(f"Bayesian self-test {att}: p(left, rope, right) = {tuple(round(v, 3) for v in r['p'])}, R-hat {r['rhat']:.4f}, "
                f"ESS {r['ess']:.0f}, worst chain {100 * r['div_max_chain']:.3f} % divergent, {r['seconds']:.0f}s")
            if att == "A0":
                ok = r["p"][0] > 0.9; p0 = r["p"]
            elif p0 is None or max(abs(a - b) for a, b in zip(r["p"], p0)) > 0.02:
                log(f"WARNING: refit {att} disagrees with A0 on the synthetic data: tell me before the final analysis")
        except Exception as e:
            log(f"{'ERROR' if att == 'A0' else 'WARNING'}: self-test {att} failed: {type(e).__name__}: {str(e)[:500]}")
    log("Bayesian self-test " + ("PASSED" if ok else "FAILED: the pre-registered hierarchical test is not available"))
    return ok


def decide(p):
    if p[0] > 0.95:
        return "PIML better"
    if p[1] > 0.95:
        return "no practical difference"
    if p[2] > 0.95:
        return "baseline better"
    return "inconclusive"


def analyse():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import stats
    # sorted: glob returns the folders in a different order on every machine, which permuted the rows of the tests (D5)
    recs = [json.load(open(p)) for p in sorted(glob.glob(f"{OUT}/runs/*/metrics.json"))]
    if not recs:
        print("no runs"); return
    R = pd.DataFrame(recs)
    R.drop(columns=["blocks"]).to_csv(f"{OUT}/runs.csv", index=False)
    tun = [json.load(open(p)) for p in sorted(glob.glob(f"{OUT}/tuning/*.json"))]
    T = pd.DataFrame([dict(fold=t["fold"], method=t["method"], best_val_rmse=t["best_val_rmse"], seconds=t["seconds"],
                           cfg=json.dumps(t["best"])) for t in tun])
    T.to_csv(f"{OUT}/tuning.csv", index=False)
    S = []
    # 1. main table
    g = R.groupby(["fold", "cond", "method"])
    main = []
    for (k, c, m), x in g:
        lo, hi = boot_ci(x.rmse)
        main.append(dict(fold=k, cond=c, method=m, n=len(x), rmse_mean=x.rmse.mean(), rmse_sd=x.rmse.std(), ci_lo=lo, ci_hi=hi,
                         mae=x.mae.mean(), nasa=x.nasa.mean(), rmse_late=x.rmse_late.mean(), ph=x.ph.mean(),
                         train_s=x.train_seconds.mean()))
    main = pd.DataFrame(main); main.to_csv(f"{OUT}/table_main.csv", index=False)
    S.append("# PM-09 results summary (auto-generated)\n\n## Main table (RMSE in cycles; 95 % bootstrap CI over seeds)\n" +
             md(main[["fold", "cond", "method", "n", "rmse_mean", "rmse_sd", "ci_lo", "ci_hi", "ph"]]))
    # gap G = ln(RMSE_ood / RMSE_id), same fold, seed, test units
    P = R.pivot_table(index=["fold", "seed", "method"], columns="cond", values="rmse").dropna()
    P["G"] = np.log(P["ood"] / P["id"]); P = P.reset_index()
    gaps = P.groupby(["fold", "method"]).G.agg(["mean", "std", "count"]).reset_index()
    gaps.to_csv(f"{OUT}/table_gap.csv", index=False)
    S.append("## OOD gap G = ln(RMSE_OOD / RMSE_ID)\n" + md(gaps))
    # strongest data-driven baseline B* per fold: lowest mean validation RMSE, OOD condition
    O = R[R.cond == "ood"]
    bstar = {k: O[(O.fold == k) & O.method.isin(DATA)].groupby("method").val_rmse.mean().idxmin() for k in sorted(O.fold.unique())
             if not O[(O.fold == k) & O.method.isin(DATA)].empty}
    bstar_test = {k: O[(O.fold == k) & O.method.isin(DATA)].groupby("method").rmse.mean().idxmin() for k in bstar}
    S.append(f"## Strongest data-driven baseline B* per fold (validation RMSE, training classes only)\n{bstar}\n\n"
             f"(sensitivity, chosen by test RMSE: {bstar_test})")
    B = block_table(R)
    B.to_csv(f"{OUT}/table_blocks.csv", index=False)
    # DEVIATIONS D4: the hierarchical test needs every block x seed; a block with test units in one half only has no
    # values for the other five seeds (known from the splits alone), so it is left out of this test and only of this test.
    nh = B.groupby(["fold", "block"]).half.nunique(); nf = B.groupby("fold").half.nunique()
    one_half = sorted(b for (k, b), v in nh.items() if v < nf[k])
    BH = B[~B.block.isin(one_half)]
    S.append(f"Blocks left out of the hierarchical test (test units in one half only, DEVIATIONS D4): {one_half or 'none'}; "
             f"{BH.block.nunique()} of {B.block.nunique()} blocks used")
    rows = []
    for ref_name, refmap in (("B*", bstar), ("cnn", {k: "cnn" for k in bstar}), ("B*_by_test", bstar_test)):
        for p_m in PIML + EXPL:
            for outcome, rope_list in (("H1 OOD RMSE", (0.05, 0.02)), ("H2 gap G", (0.05, 0.02))):
                Xs, Ys = [], []
                for k, ref in refmap.items():
                    if outcome.startswith("H1"):
                        bp = BH[(BH.cond == "ood") & (BH.fold == k)].pivot_table(index=["block", "seed"], columns="method", values="rmse")
                        if p_m not in bp or ref not in bp:
                            continue
                        sc = bp[p_m] / bp[ref] - 1          # relative RMSE, > 0 = P worse
                        s_p, s_r = sc.unstack("seed"), 0 * sc.unstack("seed")
                    else:
                        bo = BH[BH.fold == k].pivot_table(index=["block", "seed", "method"], columns="cond", values="rmse")
                        bo = bo.reindex(columns=["ood", "id"])
                        if p_m == "hybrid_strict":     # X2 has no own ID run: its ID reference is P1's ID run
                            idh = bo.xs("hybrid", level="method")["id"]
                            bo = bo.drop(index="hybrid_strict", level="method", errors="ignore")
                            st = BH[(BH.fold == k) & (BH.method == "hybrid_strict") & (BH.cond == "ood")].set_index(["block", "seed"]).rmse
                            gp = np.log(st / idh.reindex(st.index))
                        else:
                            if p_m not in bo.index.get_level_values("method"):
                                continue
                            x = bo.xs(p_m, level="method"); gp = np.log(x["ood"] / x["id"])
                        if ref not in bo.index.get_level_values("method"):
                            continue
                        xr = bo.xs(ref, level="method"); gr = np.log(xr["ood"] / xr["id"])
                        sc = (gp - gr.reindex(gp.index)).dropna()
                        s_p, s_r = sc.unstack("seed"), 0 * sc.unstack("seed")
                    Xs.append(s_p); Ys.append(s_r)
                name = f"{p_m} vs {ref_name} | {outcome}"
                Xm = pd.concat(Xs).dropna(axis=1, how="any").values if Xs else np.zeros((0, 0)); Ym = np.zeros_like(Xm)
                if Xm.shape[0] < 2 or Xm.shape[1] < 2:       # never skip a planned contrast silently
                    log(f"NOT TESTABLE: {name}: {Xm.shape[0]} blocks x {Xm.shape[1]} complete seeds")
                    rows += [dict(contrast=f"{p_m} vs {ref_name}", outcome=outcome, rope=rope, blocks=Xm.shape[0], seeds=Xm.shape[1],
                                  decision="not testable", test="none", primary=bool(p_m in PIML and ref_name in ("B*", "cnn")
                                                                                        and rope == 0.05)) for rope in rope_list]
                    continue
                for rope in rope_list:
                    # baycomp: x = -score of P (higher better), y = 0 reference -> 'left' prob = P better
                    p, used, conv = bayes(-Xm, Ym, rope, name)
                    rows.append(dict(contrast=f"{p_m} vs {ref_name}", outcome=outcome, rope=rope, blocks=Xm.shape[0],
                                     seeds=Xm.shape[1], mean_score=float(np.nanmean(Xm)), p_piml_better=p[0], p_rope=p[1],
                                     p_baseline_better=p[2], converged=conv, test=used,
                                     decision=decide(p) if conv else "not converged (inconclusive)" if np.isfinite(p[0]) else "n/a",
                                     primary=bool(p_m in PIML and ref_name in ("B*", "cnn") and rope == 0.05)))
    if DRY:
        log(f"cache check: {sum(BAYES_LOG)} of {len(rows)} tests can be reused, {len(rows) - sum(BAYES_LOG)} to fit"); return sum(BAYES_LOG)
    BT = pd.DataFrame(rows); BT.to_csv(f"{OUT}/table_bayes.csv", index=False)
    pd.DataFrame(BAYES_LOG).to_csv(f"{OUT}/table_bayes_diag.csv", index=False)      # every attempt (DEVIATIONS D3)
    if not BT.empty:
        S.append("## Pre-registered Bayesian tests (score: relative OOD RMSE for H1, difference in G for H2; >0 = PIML worse)\n" +
                 md(BT[BT.primary].drop(columns=["primary"])) + "\n\nSensitivity rows (ROPE 2 %, B* by test RMSE, exploratory X1/X2): "
                 "`table_bayes.csv`; all sampler attempts and diagnostics (rule D3): `table_bayes_diag.csv`")
    # Friedman + Nemenyi on OOD block RMSE ranks (D1-D4, P1-P3)
    try:
        import scikit_posthocs as sp
        F = B[(B.cond == "ood") & B.method.isin(TUNED)].groupby(["block", "method"]).rmse.mean().unstack().dropna()
        if F.shape[0] >= 3 and F.shape[1] >= 3:
            st_, pv = stats.friedmanchisquare(*[F[c] for c in F.columns])
            nem = sp.posthoc_nemenyi_friedman(F.values); nem.index = nem.columns = F.columns
            nem.to_csv(f"{OUT}/table_nemenyi.csv")
            ranks = F.rank(axis=1).mean().sort_values()
            S.append(f"## Friedman over {F.shape[0]} blocks: chi2 = {st_:.3f}, p = {pv:.3g}\nMean ranks (1 = best):\n" +
                     md(ranks.reset_index().rename(columns={0: "mean_rank"})))
            plt.figure(figsize=(7, 2.2))
            try:
                sp.critical_difference_diagram(ranks, nem)
            except Exception:
                plt.barh(ranks.index, ranks.values)
            plt.title("OOD RMSE ranks"); plt.tight_layout(); plt.savefig(f"{OUT}/fig_cd_diagram.png", dpi=150); plt.close()
    except Exception as e:
        S.append(f"Friedman/Nemenyi failed: {e}")
    # per fold Wilcoxon + Cliff's delta (P vs B*), OOD RMSE over seeds
    wr = []
    for k, ref in bstar.items():
        for p_m in PIML:
            a = O[(O.fold == k) & (O.method == p_m)].set_index("seed").rmse
            b = O[(O.fold == k) & (O.method == ref)].set_index("seed").rmse
            idx = a.index.intersection(b.index)
            if len(idx) < 2:
                continue
            try:
                pval = stats.wilcoxon(a[idx], b[idx]).pvalue
            except Exception:
                pval = float("nan")
            dl = cliffs_delta(a[idx], b[idx]); bs = np.random.RandomState(0)
            boots = [cliffs_delta(a[idx].values[i], b[idx].values[i]) for i in
                     (bs.randint(0, len(idx), len(idx)) for _ in range(2000))]
            wr.append(dict(fold=k, contrast=f"{p_m} vs {ref}", n=len(idx), median_diff=float(np.median(a[idx] - b[idx])),
                           p=pval, cliffs_delta=dl, d_lo=float(np.percentile(boots, 2.5)), d_hi=float(np.percentile(boots, 97.5))))
    W = pd.DataFrame(wr)
    if not W.empty:
        W["p_holm"] = holm(W.p.fillna(1).values); W.to_csv(f"{OUT}/table_wilcoxon.csv", index=False)
        S.append("## Per-fold Wilcoxon (OOD RMSE, P vs B*), Holm-corrected; Cliff's delta (< 0 = PIML lower RMSE)\n" + md(W))
    # figure: ID vs OOD RMSE per method and fold
    fig, ax = plt.subplots(1, len(bstar) or 1, figsize=(4 * max(1, len(bstar)), 3.2), squeeze=False)
    for i, k in enumerate(sorted(bstar)):
        x = main[main.fold == k].pivot(index="method", columns="cond", values="rmse_mean").reindex(METHODS).dropna(how="all")
        x.plot.bar(ax=ax[0, i], rot=60); ax[0, i].set_title(f"fold {k} (test class {k})"); ax[0, i].set_ylabel("RMSE (cycles)")
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_id_vs_ood.png", dpi=150); plt.close()
    cal = [json.load(open(p)) for p in glob.glob(f"{OUT}/calib/*.json")]
    if cal:
        S.append("## P1 calibration (surrogate hold-out R^2; theta-hat RMSE in normalised units; never used for selection)\n" +
                 md(pd.DataFrame([dict(key=c["key"], r2=c["surrogate_r2_holdout"], theta_rmse_mean=np.mean(list(c["theta_rmse_norm"].values())),
                                       seconds=c["seconds"]) for c in cal])))
    fails = glob.glob(f"{WORK}/claims/*.failed")
    S.append(f"## Failed jobs: {len(fails)}\n" + "\n".join(os.path.basename(f) for f in fails))
    S.append(f"## Compute\nTotal train seconds (runs): {R.train_seconds.sum():.0f}; tuning seconds: {T.seconds.sum() if len(T) else 0:.0f}")
    open(f"{OUT}/SUMMARY.md", "w", encoding="utf-8").write("\n\n".join(S))
    log("analysis written to SUMMARY.md")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true"); ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--worker", type=int); ap.add_argument("--nworkers", type=int, default=1)
    ap.add_argument("--bayes-selftest", action="store_true"); ap.add_argument("--missing", action="store_true")
    ap.add_argument("--cache-check", type=int, metavar="MIN")
    a = ap.parse_args()
    if a.bayes_selftest:
        sys.exit(0 if bayes_selftest() else 1)
    if a.prepare:
        prepare()
    elif a.missing:
        print(len(missing_runs()))
    elif a.cache_check is not None:    # before anything slow: are the fits of the earlier sessions really reusable?
        DRY = True; n = analyse()
        if n < a.cache_check:
            log(f"CACHE CHECK FAILED: {n} reusable tests, expected at least {a.cache_check}"); sys.exit(4)
        log("cache check PASSED")
    elif a.analyse:
        m = missing_runs()
        if m:                          # DEVIATIONS D2: no analysis on partial results
            log(f"analysis skipped: {len(m)} planned runs are missing"); sys.exit(3)
        analyse()
    elif a.worker is not None:
        worker(a.worker, a.nworkers)
