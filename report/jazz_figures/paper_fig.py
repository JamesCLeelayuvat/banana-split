"""Training-curve figure for the paper: validation loss, learning rate, DPO margin.

Usage: python paper_fig.py HISTORY_JSON OUT_PNG
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

hist = json.load(open(sys.argv[1]))
SERIES = ["#257de0", "#f47230", "#00b894"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "text.color": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": GRID, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 8.5,
    "axes.titlelocation": "left", "legend.frameon": False,
})

RUNS = [("o2741iek", "From scratch"),
        ("35l57ra9", "Pre-trained, 100-ep. sched."),
        ("dr3iefzl", "Pre-trained, 25-ep. sched.")]


def epochs(rid):
    rows = [r for r in hist[rid]["rows"] if r.get("val/loss") is not None and r.get("train/lr") is not None]
    return [r["epoch"] for r in rows], [r["val/loss"] for r in rows], [r["train/lr"] for r in rows]


fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.25), dpi=300,
                         gridspec_kw={"width_ratios": [1.25, 1, 1.25]})
ax1, ax2, ax3 = axes

for (rid, label), c in zip(RUNS, SERIES):
    ep, loss, lr = epochs(rid)
    ax1.plot(ep, loss, color=c, lw=1.5, label=label)
    b = min(range(len(loss)), key=loss.__getitem__)
    ax1.plot(ep[b], loss[b], "o", ms=4.5, color=c, mec="white", mew=1, zorder=3)
    ax2.plot(ep, [x * 1e4 for x in lr], color=c, lw=1.5, label=label)
ax1.set_ylim(1.64, 1.90)
ax1.set_xlim(0, 39)
ax1.set_xlabel("Epoch")
ax1.set_title("(a) Weimar validation loss")
ax1.annotate("scratch starts at 2.65", (4.3, 1.84), xytext=(8, 1.86), fontsize=7, color=INK2,
             arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
ax2.legend(loc="center right", fontsize=6.3, handlelength=1.4, borderaxespad=0.2)

ax2.set_xlim(0, 39)
ax2.set_ylim(0, 3.2)
ax2.set_xlabel("Epoch")
ax2.set_title(r"(b) Learning rate ($\times10^{-4}$)")

dpo = [r for r in hist["bevtjo6y"]["rows"] if r.get("dpo/margin") is not None]
steps = [r["_step"] for r in dpo]
margin = [r["dpo/margin"] for r in dpo]
ax3.plot(steps, margin, color=SERIES[0], lw=1.2)
for x in (32.5, 64.5, 96.5):
    ax3.axvline(x, color=INK2, lw=0.6, ls=(0, (2, 2)))
for x, t in ((16, "R1 E1"), (48, "R1 E2"), (80, "R2 E1"), (112, "R2 E2")):
    ax3.text(x, 1.47, t, ha="center", fontsize=6.5, color=INK2)
ax3.set_ylim(-0.1, 1.58)
ax3.set_xlim(0, 129)
ax3.set_xlabel("DPO step")
ax3.set_title("(c) DPO margin (nats)")

fig.tight_layout(pad=0.4, w_pad=1.0)
fig.savefig(sys.argv[2])
