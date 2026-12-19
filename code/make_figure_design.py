"""PM-09 Figure 1 (study design) and the graphical abstract. Counts come from the saved split tables; trains nothing.
Usage: python code/make_figure_design.py   (from the PM-09 folder)"""
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(HERE, "kaggle_output_full_s4", "results"); F = os.path.join(HERE, "manuscript", "figures")
BLUE, ORANGE, GREEN, GREY, INK, MUTE, LINE = "#257de0", "#f47230", "#008a17", "#d9d9d9", "#1f1f1f", "#666666", "#8c8c8c"
CLS = {1: ("short", BLUE), 2: ("medium", ORANGE), 3: ("long", GREEN)}
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "text.color": INK})

# engine counts per sub-dataset and class, from the saved unit table
u = pd.read_csv(os.path.join(R, "unit_classes.csv"))
dcol = [c for c in u.columns if c.lower() in ("ds", "dataset", "subset", "sub_dataset")][0]
fcol = [c for c in u.columns if c.lower() in ("fc", "flight_class", "class")][0]
DS = ["DS01", "DS02", "DS03", "DS04", "DS05", "DS06", "DS07", "DS08a", "DS08c"]
u[dcol] = u[dcol].astype(str).str.replace("N-CMAPSS_", "").str.replace(".h5", "")
cnt = u.groupby([fcol, dcol]).size().unstack(fill_value=0).reindex(columns=DS, fill_value=0)
assert int(cnt.values.sum()) == 99, cnt


def box(ax, x, y, w, h, fc="white", ec=LINE, lw=.8, txt=None, tc=INK, fs=7.5, **kw):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw))
    if txt:
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, color=tc, **kw)


def arrow(ax, a, b, col=INK):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7, lw=.8, color=col, shrinkA=0, shrinkB=0))


def panel_engines(ax):
    """(a) one square per engine, by sub-dataset (columns) and flight class (rows)."""
    ax.set_xlim(-1.6, 9.2); ax.set_ylim(-0.6, 3.25); ax.axis("off"); ax.invert_yaxis()
    for j, d in enumerate(DS):
        ax.text(j + .5, -.2, d, ha="center", va="center", fontsize=6.5, color=MUTE)
    for i, k in enumerate((1, 2, 3)):
        name, col = CLS[k]
        ax.text(-.1, i + .5, f"{name}\n({int(cnt.loc[k].sum())})", ha="right", va="center", fontsize=7)
        for j, d in enumerate(DS):
            ax.add_patch(Rectangle((j, i), 1, 1, fc="white", ec="#cfcfcf", lw=.5))
            n = int(cnt.loc[k, d])
            for m in range(n):                      # up to 7 engines: 3 x 3 grid of small squares
                r, c = divmod(m, 3)
                ax.add_patch(Rectangle((j + .1 + c * .28, i + .1 + r * .28), .22, .22, fc=col, ec="none"))
    ax.set_title("(a) 99 engines: one square each", fontsize=8.5, loc="left")


def panel_folds(ax):
    """(b) leave-one-flight-class-out, with the size-matched ID control on the same test half."""
    ax.set_xlim(-2.4, 3.2); ax.set_ylim(-0.7, 7.3); ax.axis("off"); ax.invert_yaxis()
    for j, k in enumerate((1, 2, 3)):
        ax.text(j + .5, -.35, CLS[k][0], ha="center", fontsize=7, color=CLS[k][1])
    y = 0
    for k in (1, 2, 3):
        for cond in ("OOD", "ID"):
            ax.text(-.15, y + .5, f"Fold {k}, {cond}", ha="right", va="center", fontsize=7)
            for j, c in enumerate((1, 2, 3)):
                col = CLS[c][1]
                if c == k:
                    # test half (hatched) and the other half: unused in OOD, in the training pool in ID
                    box(ax, j, y + .05, .5, .9, fc="white", ec=col, lw=1)
                    ax.add_patch(Rectangle((j, y + .05), .5, .9, fc="none", ec=col, hatch="////", lw=0))
                    box(ax, j + .5, y + .05, .5, .9, fc=(col if cond == "ID" else "white"), ec=col, lw=1,
                        txt=None if cond == "ID" else "-", tc=MUTE)
                else:
                    box(ax, j, y + .05, 1, .9, fc=col, ec=col, lw=1)
            y += 1
        y += .1
    ax.add_patch(Rectangle((-2.3, 6.45), .3, .25, fc=MUTE, ec=MUTE)); ax.text(-1.9, 6.57, "training pool", va="center", fontsize=6.5)
    ax.add_patch(Rectangle((-.3, 6.45), .3, .25, fc="white", ec=MUTE, hatch="////", lw=.6)); ax.text(.1, 6.57, "test half", va="center", fontsize=6.5)
    ax.text(1.35, 6.57, "– not used", va="center", fontsize=6.5)
    ax.text(-2.3, 7.05, "ID pool is subsampled to the OOD pool size", va="center", fontsize=6.5, color=MUTE)
    ax.set_title("(b) Three folds × two conditions", fontsize=8.5, loc="left")


def panel_knowledge(ax):
    """(c) where physical knowledge enters the shared CNN backbone."""
    ax.set_xlim(0, 10); ax.set_ylim(0, 4.6); ax.axis("off")
    box(ax, .1, 2.9, 2.0, .7, txt="flight conditions ω", fs=7); box(ax, .1, 2.05, 2.0, .7, txt="14 sensors $x_s$", fs=7)
    box(ax, .1, 1.2, 2.0, .7, txt="cycle index t", fs=7)
    box(ax, 4.1, 1.9, 1.7, 1.2, txt="CNN\nbackbone", fs=8, lw=1.1); box(ax, 7.2, 2.15, 1.4, .7, txt="RUL ŷ", fs=8, lw=1.1)
    for yy in (3.25, 2.4, 1.55):
        arrow(ax, (2.1, yy), (4.1, 2.5))
    arrow(ax, (5.8, 2.5), (7.2, 2.5))
    # P2: inputs
    box(ax, 2.35, 3.85, 1.6, .6, fc="#f2f2f2", txt="P2: corrected\n$x_s/θ_2$, $x_s/δ_2$", fs=6.3)
    ax.text(4.05, 4.15, "inputs (P2)", va="center", fontsize=6.5, color=MUTE)
    arrow(ax, (3.15, 3.85), (3.1, 2.5), col=MUTE)
    # P1: structure
    box(ax, .1, .1, 3.9, .75, fc="#f2f2f2", txt="P1: surrogate $D_φ(ω, θ)$ + UKF → $\\hat θ$, $D_φ(ω,\\hat θ)$", fs=6.3)
    arrow(ax, (3.2, .85), (4.4, 1.9), col=MUTE)
    # P3: loss
    box(ax, 6.0, .1, 3.9, .75, fc="#f2f2f2", txt="P3: loss + λ·‖∂û/∂t − N(t, z, û, ∂û/∂z)‖²", fs=6.3)
    arrow(ax, (7.9, .85), (7.9, 2.15), col=MUTE)
    ax.text(.1, -.05, "structure (P1)", fontsize=6.5, color=MUTE, va="top"); ax.text(6.0, -.05, "training constraint (P3)", fontsize=6.5, color=MUTE, va="top")
    ax.set_title("(c) Where physical knowledge enters", fontsize=8.5, loc="left")


fig = plt.figure(figsize=(7.4, 5.6))
gs = fig.add_gridspec(2, 2, width_ratios=[1.55, 1], height_ratios=[1, 1.05], hspace=.28, wspace=.05)
panel_engines(fig.add_subplot(gs[0, 0])); panel_folds(fig.add_subplot(gs[0, 1])); panel_knowledge(fig.add_subplot(gs[1, :]))
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(F, f"fig0_design.{ext}"), dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)

# graphical abstract: design (b) + the primary answer
b = pd.read_csv(os.path.join(R, "table_bayes.csv")); b = b[b.primary]; assert len(b) == 12
fig = plt.figure(figsize=(7.4, 2.9)); gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.3], wspace=.35)
ga = fig.add_subplot(gs[0, 0]); panel_folds(ga); ga.set_title("Leave one flight class out, with an ID control", fontsize=8.5, loc="left")
a = fig.add_subplot(gs[0, 1]); v = np.sort(b.p_piml_better.values)[::-1]
a.bar(range(12), v, color=BLUE, width=.7); a.axhline(.95, color=INK, lw=.9, ls="--")
a.text(11.4, .97, "decision limit 0.95", ha="right", va="bottom", fontsize=7)
a.set_ylim(0, 1.05); a.set_xticks([]); a.set_xlabel("12 primary tests, sorted"); a.set_ylabel("P(physics-informed better)")
for s in ("top", "right"):
    a.spines[s].set_visible(False)
a.set_title("12 pre-specified tests: none conclusive", fontsize=8.5, loc="left")
fig.savefig(os.path.join(F, "graphical_abstract.png"), dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig)
print("max P(PIML better) =", v.max().round(3), "| engines", int(cnt.values.sum()))
