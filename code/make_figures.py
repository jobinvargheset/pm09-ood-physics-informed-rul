"""PM-09 manuscript figures. Reads only the saved Kaggle result tables; trains nothing.
Usage: python code/make_figures.py   (from the PM-09 folder)"""
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(HERE, "kaggle_output_full_s4", "results"); F = os.path.join(HERE, "manuscript", "figures"); os.makedirs(F, exist_ok=True)
BLUE, ORANGE, GREY, INK, MUTE = "#257de0", "#f47230", "#d9d9d9", "#1f1f1f", "#666666"
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#b0b0b0", "xtick.color": MUTE, "ytick.color": INK, "text.color": INK, "axes.labelcolor": INK})
NAME = {"lgbm": "LightGBM", "cnn": "CNN", "lstm": "LSTM", "transformer": "Transformer", "hybrid": "P1 hybrid", "pifeat": "P2 physics inputs", "deephpm": "P3 DeepHPM"}
FOLD = {1: "Fold 1: short flights unseen", 2: "Fold 2: medium flights unseen", 3: "Fold 3: long flights unseen"}

def save(fig, n):
    fig.savefig(os.path.join(F, n + ".png"), dpi=300, bbox_inches="tight", facecolor="white"); fig.savefig(os.path.join(F, n + ".pdf"), bbox_inches="tight"); plt.close(fig)

# Fig 2: RMSE on the same test units, trained with and without the test class
m = pd.read_csv(os.path.join(R, "table_main.csv")); fig, ax = plt.subplots(1, 3, figsize=(7.4, 3.3), sharey=True, sharex=True)
for k, a in zip((1, 2, 3), ax):
    for i, me in enumerate(NAME):
        for c, col, dy, mk in (("id", BLUE, -.14, "o"), ("ood", ORANGE, .14, "s")):
            r = m[(m.fold == k) & (m.cond == c) & (m.method == me)].iloc[0]
            a.plot([r.ci_lo, r.ci_hi], [i + dy] * 2, color=col, lw=2); a.plot(r.rmse_mean, i + dy, mk, color=col, ms=6, mec="white", mew=.8)
    a.axhline(3.5, color="#b0b0b0", lw=.8, ls=":"); a.set_title(FOLD[k], fontsize=8.5, loc="left"); a.grid(axis="x", color="#eeeeee"); a.set_axisbelow(True); a.tick_params(length=0)
ax[0].set_yticks(range(len(NAME)), list(NAME.values())); ax[0].invert_yaxis(); ax[1].set_xlabel("RMSE (cycles), mean over 10 seeds with 95 % bootstrap interval")
fig.legend(handles=[Line2D([], [], color=BLUE, marker="o", lw=2, label="Training includes the test class (ID control)"), Line2D([], [], color=ORANGE, marker="s", lw=2, label="Test class unseen (OOD)")], loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(.5, 1.06))
fig.tight_layout(); save(fig, "fig2_rmse_id_ood")

# Fig 1: the 12 primary tests
b = pd.read_csv(os.path.join(R, "table_bayes.csv")); b = b[b.primary]; assert len(b) == 12
fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True)
rows = [(p, ref) for ref in ("B*", "cnn") for p in ("hybrid", "pifeat", "deephpm")]
for a, h, t in zip(ax, ("H1", "H2"), ("H1: error on the unseen class", "H2: loss of accuracy (gap G)")):
    for i, (p, ref) in enumerate(rows):
        r = b[(b.contrast == f"{p} vs {ref}") & b.outcome.str.startswith(h)].iloc[0]; x = 0
        for v, col, tc in ((r.p_piml_better, BLUE, "white"), (r.p_rope, GREY, INK), (r.p_baseline_better, ORANGE, INK)):
            a.barh(i, v, left=x, color=col, height=.62, edgecolor="white", lw=1.5)
            if v >= .12: a.text(x + v / 2, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color=tc)
            x += v
    a.set_title(t, fontsize=9, loc="left"); a.set_xlim(0, 1); a.axhline(2.5, color="#b0b0b0", lw=.8, ls=":"); a.tick_params(length=0); a.set_xlabel("Probability")
ax[0].set_yticks(range(6), [f"{NAME[p]} vs {'B*' if ref == 'B*' else 'CNN'}" for p, ref in rows]); ax[0].invert_yaxis()
fig.legend(handles=[Patch(color=BLUE, label="Physics-informed better"), Patch(color=GREY, label="Within ±5 %"), Patch(color=ORANGE, label="Data-driven better")], loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.5, 1.07))
fig.tight_layout(); save(fig, "fig1_primary_tests")

# Fig 3 (post hoc): block means of the H1 score
t = pd.read_csv(os.path.join(R, "table_blocks.csv")); t = t[(t.cond == "ood") & ~t.block.str.endswith("_other")]
P = t.pivot_table(index=["fold", "block", "seed"], columns="method", values="rmse"); BS = {1: "lstm", 2: "lstm", 3: "transformer"}; out = []
fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.4), sharey=True, sharex=True); mk = {1: "o", 2: "s", 3: "^"}; cl = {1: "#257de0", 2: "#f47230", 3: "#008a17"}
for a, ref in zip(ax, ("B*", "cnn")):
    a.axvspan(-5, 5, color="#eeeeee", lw=0); a.axvline(0, color="#b0b0b0", lw=.8)
    for i, p in enumerate(("hybrid", "pifeat", "deephpm")):
        for k in (1, 2, 3):
            w = P.loc[k]; s = 100 * (w[p] / w[BS[k] if ref == "B*" else "cnn"] - 1).groupby("block").mean()
            y = i + (k - 2) * .24 + np.linspace(-.07, .07, len(s)); a.plot(s.values, y, mk[k], color=cl[k], ms=6, mec="white", mew=.8)
            out += [(p, ref, k, n, v) for n, v in s.items()]
    a.set_title(f"Against {'B* (LSTM or Transformer)' if ref == 'B*' else 'the CNN (same backbone)'}", fontsize=9, loc="left"); a.tick_params(length=0); a.set_xlabel("Relative OOD RMSE (%)")
ax[0].set_yticks(range(3), ["P1 hybrid", "P2 physics\ninputs", "P3 DeepHPM"]); ax[0].set_ylim(2.5, -.5)
fig.legend(handles=[Line2D([], [], color=cl[k], marker=mk[k], ls="", label=l) for k, l in ((1, "Fold 1 (short)"), (2, "Fold 2 (medium)"), (3, "Fold 3 (long)"))] + [Patch(color="#eeeeee", label="Within ±5 %")], loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(.5, 1.07))
fig.tight_layout(); save(fig, "fig3_block_scores")
o = pd.DataFrame(out, columns=["p", "ref", "fold", "block", "v"]); g = o.groupby(["p", "ref"]).v
print(pd.DataFrame(dict(n=g.size(), mean=g.mean(), min=g.min(), max=g.max(), better=g.apply(lambda x: (x < -5).sum()), within=g.apply(lambda x: (x.abs() <= 5).sum()), worse=g.apply(lambda x: (x > 5).sum()))).round(1)); print(o.groupby(["p", "ref", "fold"]).v.mean().unstack().round(1))
