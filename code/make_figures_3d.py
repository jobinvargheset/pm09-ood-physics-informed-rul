"""PM-09 three-dimensional result figures (descriptive). Reads only the saved per-run predictions and tables; trains nothing.
Usage: python code/make_figures_3d.py   (from the PM-09 folder)
fig4_rmse_3d       : mean RMSE by fold x method, ID control and OOD side by side (3D bars)
fig5_error_life_3d : mean absolute error over the life of the unseen-class engines, per method (3D ribbons), OOD
fig6_traj_3d       : true and predicted RUL of test engines over their life (3D lines), OOD, seed 0, first six engines
All values are means over runs in runs/*/preds.npz or table_main.csv; no test is made on them."""
import os, glob
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(HERE, "kaggle_output_full_s4", "results"); F = os.path.join(HERE, "manuscript", "figures")
BLUE, ORANGE, GREEN, GREY, INK, MUTE = "#257de0", "#f47230", "#008a17", "#bdbdbd", "#1f1f1f", "#666666"
plt.rcParams.update({"font.size": 8.5, "font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTE, "ytick.color": MUTE})
DD = ["lgbm", "cnn", "lstm", "transformer"]; PI = ["hybrid", "pifeat", "deephpm"]; METH = DD + PI
NAME = {"lgbm": "LightGBM", "cnn": "CNN", "lstm": "LSTM", "transformer": "Transformer", "hybrid": "P1 hybrid",
        "pifeat": "P2 phys. inputs", "deephpm": "P3 DeepHPM"}
DDC = ["#9e9e9e", "#7a7a7a", "#5a5a5a", "#3a3a3a"]; PIC = ["#f47230", "#c94f12", "#ffa266"]
COL = dict(zip(METH, DDC + PIC))
FOLD = {1: "Fold 1: short flights unseen", 2: "Fold 2: medium flights unseen", 3: "Fold 3: long flights unseen"}
BSTAR = {1: "lstm", 2: "lstm", 3: "transformer"}


def save(fig, n):
    fig.savefig(os.path.join(F, n + ".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(F, n + ".pdf"), bbox_inches="tight"); plt.close(fig)


def clean(ax):
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_facecolor((1, 1, 1, 0)); a.pane.set_edgecolor("#d0d0d0"); a._axinfo["grid"]["color"] = "#ececec"
    ax.tick_params(pad=0, length=0)


runs = pd.read_csv(os.path.join(R, "runs.csv")); runs = runs[runs.method.isin(METH)]
assert len(runs) == 420, len(runs)


def load(rid):
    z = np.load(os.path.join(R, "runs", rid, "preds.npz"))
    d = pd.DataFrame({k: z[k] for k in ("unit", "cyc", "y", "p")})
    d["life"] = 1 - d.y / d.groupby("unit").y.transform("max").add(1)        # as in pm09.py: life = 1 - RUL / EOL
    return d


# ---------------- Figure 4: 3D bars of mean RMSE ----------------
m = pd.read_csv(os.path.join(R, "table_main.csv"))
fig = plt.figure(figsize=(7.4, 4.8)); ax = fig.add_subplot(111, projection="3d"); clean(ax)
dx, dy = 0.34, 0.45; YS = 1.7
for j, k in enumerate((1, 2, 3)):
    for i, me in enumerate(METH):
        for c, off, col in (("id", -0.2, BLUE), ("ood", 0.2, ORANGE)):
            v = m[(m.fold == k) & (m.cond == c) & (m.method == me)].rmse_mean.iloc[0]
            ax.bar3d(i + off - dx / 2, YS * j - dy / 2, 0, dx, dy, v, color=col, alpha=.95 if c == "ood" else .75,
                     edgecolor="white", linewidth=.4, shade=True)
ax.set_xticks(range(7)); ax.set_xticklabels([NAME[x].replace(" ", "\n", 1) for x in METH], fontsize=6.8, ha="center", va="top")
ax.set_yticks([0, YS, 2 * YS]); ax.set_yticklabels(["Fold 1\nshort", "Fold 2\nmedium", "Fold 3\nlong"], fontsize=7.5)
ax.set_zlabel("Mean RMSE (cycles)", labelpad=2); ax.view_init(elev=30, azim=-70); ax.set_box_aspect((2.6, 1.5, .9))
fig.legend(handles=[Patch(color=BLUE, alpha=.75, label="Test class in training (ID control)"),
                    Patch(color=ORANGE, label="Test class unseen (OOD)")], loc="upper center", ncol=2, frameon=False)
save(fig, "fig4_rmse_3d")

# ---------------- Figure 5: error over life, OOD (3D ribbons) ----------------
bins = np.linspace(0, 1, 11); mid = (bins[:-1] + bins[1:]) / 2
fig = plt.figure(figsize=(7.6, 3.4)); E = {}
for f_i, k in enumerate((1, 2, 3)):
    ax = fig.add_subplot(1, 3, f_i + 1, projection="3d"); clean(ax)
    for i, me in enumerate(METH):
        acc = []
        for rid in runs[(runs.fold == k) & (runs.cond == "ood") & (runs.method == me)].id:
            d = load(rid); d["b"] = np.clip(np.digitize(d.life, bins) - 1, 0, 9)
            acc.append((d.p - d.y).abs().groupby(d.b).mean().reindex(range(10)).values)
        e = np.nanmean(np.vstack(acc), 0); E[(k, me)] = e
        verts = [list(zip(mid, [i] * 10, e)) + [(mid[-1], i, 0), (mid[0], i, 0)]]
        ax.add_collection3d(Poly3DCollection(verts, facecolor=COL[me], alpha=.55, edgecolor=COL[me], linewidth=.8))
        ax.plot(mid, [i] * 10, e, color=COL[me], lw=1.2)
    ax.set_xlim(0, 1); ax.set_ylim(-.5, 6.5); ax.set_zlim(0, 30)
    ax.set_yticks(range(7)); ax.set_yticklabels([NAME[x] for x in METH] if k == 3 else [""] * 7, fontsize=5.8, va="center", ha="left")
    ax.set_xticks([0, .5, 1]); ax.set_xlabel("Fraction of life", labelpad=-6, fontsize=7.5)
    ax.set_zlabel("|error| (cycles)" if k == 3 else "", labelpad=-5, fontsize=7.5); ax.tick_params(axis="z", labelsize=6.5); ax.tick_params(axis="x", labelsize=6.5)
    ax.view_init(elev=22, azim=-62); ax.set_box_aspect((1.25, 1.35, .9)); ax.set_title(FOLD[k], fontsize=8, pad=-4)
fig.legend(handles=[Patch(color=DDC[2], alpha=.6, label="Data-driven (grey)"), Patch(color=ORANGE, alpha=.6, label="Physics-informed (orange)")],
           loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(.5, 1.03))
fig.subplots_adjust(wspace=.12, left=0, right=.97)
save(fig, "fig5_error_life_3d")
pd.DataFrame({f"{k}_{me}": v for (k, me), v in E.items()}, index=mid).to_csv(os.path.join(F, "fig5_error_life_3d_values.csv"))

# ---------------- Figure 6: trajectories, OOD, seed 0, first six engines ----------------
fig = plt.figure(figsize=(7.6, 3.9))
for f_i, k in enumerate((1, 3)):
    ax = fig.add_subplot(1, 2, f_i + 1, projection="3d"); clean(ax)
    sel = runs[(runs.fold == k) & (runs.cond == "ood") & (runs.seed == 0)].set_index("method").id
    T = load(sel[BSTAR[k]]); P1 = load(sel["hybrid"]); assert (T.unit.values == P1.unit.values).all()
    units = sorted(T.unit.unique())[:6]
    for j, u in enumerate(units):
        a = T[T.unit == u]; b = P1[P1.unit == u]
        ax.plot(a.cyc, [j] * len(a), a.y, color=INK, lw=1.4)
        ax.plot(a.cyc, [j] * len(a), a.p, color=BLUE, lw=1.0)
        ax.plot(b.cyc, [j] * len(b), b.p, color=ORANGE, lw=1.0)
    ax.set_yticks(range(len(units))); ax.set_yticklabels([f"E{u}" for u in units], fontsize=6.5)
    ax.set_xlabel("Flight cycle", labelpad=-4, fontsize=7.5); ax.set_zlabel("RUL (cycles)", labelpad=-4, fontsize=7.5)
    ax.tick_params(axis="x", labelsize=6.5); ax.tick_params(axis="z", labelsize=6.5)
    ax.view_init(elev=20, azim=-60); ax.set_box_aspect((1.5, 1.2, .9))
    ax.set_title(f"{FOLD[k]}  (B* = {NAME[BSTAR[k]]})", fontsize=8, pad=-2)
fig.legend(handles=[Line2D([], [], color=INK, lw=1.4, label="True RUL"), Line2D([], [], color=BLUE, label="B* (strongest data-driven)"),
                    Line2D([], [], color=ORANGE, label="P1 hybrid")], loc="upper center", ncol=3, frameon=False)
fig.subplots_adjust(wspace=.05, left=0, right=1)
save(fig, "fig6_traj_3d")
print("done")
