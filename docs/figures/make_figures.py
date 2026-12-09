"""README figures from docs/figures/wandb_export.json (exported from the W&B project jazz-solo-gen).

Run: python docs/figures/make_figures.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "wandb_export.json").read_text())

SERIES = ["#257de0", "#f47230", "#00b894"]   # categorical slots 1-3 (validated together)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": GRID, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 11,
    "axes.titlelocation": "left", "legend.frameon": False,
})


def val_loss_figure():
    runs = [("scratch_100", "From scratch (100-epoch schedule)"),
            ("ft_100", "POP909 pre-trained, fine-tuned (100-epoch schedule)"),
            ("ft_25", "POP909 pre-trained, fine-tuned (25-epoch schedule)")]
    lo, hi = 1.64, 1.86
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    for (key, label), color in zip(runs, SERIES):
        ep = list(range(1, len(DATA[key]) + 1))   # epoch number, 1-based
        loss = [r["val_loss"] for r in DATA[key]]
        ax.plot(ep, loss, color=color, lw=2, label=label, solid_capstyle="round")
        best = min(range(len(loss)), key=loss.__getitem__)
        ax.plot(ep[best], loss[best], "o", ms=7, color=color, mec="white", mew=2, zorder=3)
        ax.annotate(f"{loss[best]:.3f}", (ep[best], loss[best]), xytext=(4, -13),
                    textcoords="offset points", color=INK, fontsize=9)
        if loss[0] > hi:  # first epoch is off the zoomed scale
            first_in = next(i for i, v in enumerate(loss) if v <= hi)
            ax.annotate(f"starts at {loss[0]:.2f} (epoch 1)", (ep[first_in], loss[first_in]),
                        xytext=(8, 2), textcoords="offset points", color=INK2, fontsize=9)
    ax.set_ylim(lo, hi)
    ax.set_xlim(0, 40)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Weimar validation loss")
    ax.set_title("Validation loss: pre-training starts lower, ends about the same")
    ax.legend(loc="upper right", fontsize=9, handlelength=1.6)
    fig.text(0.01, 0.01, "Dots mark each run's best epoch (the saved checkpoint). Small model, "
             "chords + captions. Y axis zoomed.", color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(HERE / "val_loss.png")
    plt.close(fig)


def dpo_figure():
    rows = DATA["dpo"]
    steps = [r["_step"] for r in rows]
    panels = [("eval/caption_match", "Caption match (held-out)", "{:.3f}", (0.75, 0.95)),
              ("eval/reward", "Reward (held-out)", "{:.3f}", (1.0, 1.2)),
              ("eval/weimar_val_loss", "Weimar validation loss", "{:.3f}", (1.64, 1.69))]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), dpi=150)
    for ax, (key, title, fmt, ylim) in zip(axes, panels):
        vals = [r[key] for r in rows]
        ax.plot(steps, vals, color=SERIES[0], lw=2, marker="o", ms=6, mec="white", mew=1.5)
        for i in (0, len(vals) - 1):
            ax.annotate(fmt.format(vals[i]), (steps[i], vals[i]), xytext=(0, 8),
                        textcoords="offset points", ha="center", fontsize=9, color=INK)
        ax.set_ylim(*ylim)
        ax.set_title(title)
        ax.set_xlabel("DPO step")
    fig.suptitle("DPO: held-out metrics stay within noise over 128 steps", x=0.01, ha="left",
                 fontweight="bold", fontsize=12)
    fig.text(0.01, 0.01, "64 validation prompts x 4 samples each, guidance 2.0. "
             "lr 5e-6, beta 0.1, 2 rounds of 512 prompts.", color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(HERE / "dpo_eval.png")
    plt.close(fig)


if __name__ == "__main__":
    val_loss_figure()
    dpo_figure()
    print("wrote", HERE / "val_loss.png", "and", HERE / "dpo_eval.png")
