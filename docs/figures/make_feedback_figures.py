"""Figures of the human-feedback runs, from docs/figures/feedback_export.json (exported from the
W&B project jazz-solo-gen).

Run: python docs/figures/make_feedback_figures.py
"""
import json

from make_figures import HERE, INK, INK2, SERIES, plt

RUNS = json.loads((HERE / "feedback_export.json").read_text())


def agreement_figure():
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), dpi=150, sharey=True)
    for ax, run in zip(axes, RUNS.values()):
        rows = [r for r in run["epochs"] if r["epoch"] > 0]
        ep = [r["epoch"] for r in rows]
        ax.axhline(50, color=INK2, lw=1, ls="--")
        for key, label, color in (("train", "Training choices", SERIES[0]),
                                  ("held", "Held-out choices", SERIES[1])):
            y = [100 * r[f"feedback/{key}_agreement"] for r in rows]
            ax.plot(ep, y, color=color, lw=2, marker="o", ms=6, mec="white", mew=1.5, label=label)
            ax.annotate(f"{y[-1]:.0f}%", (ep[-1], y[-1]), xytext=(7, 0),
                        textcoords="offset points", va="center", fontsize=9, color=INK)
        ax.set_title(f"{run['n_pairs']} choices ({run['n_held']} held out)")
        ax.set(xlabel="Epoch", xticks=ep, xlim=(0.7, 4.7), ylim=(40, 104))
    axes[0].set_ylabel("Choices ranked correctly (%)")
    axes[0].text(0.8, 48.5, "chance", va="top", fontsize=9, color=INK2)
    axes[2].legend(loc="center right", fontsize=9, bbox_to_anchor=(1.0, 0.6))
    fig.suptitle("Feedback DPO learns its training choices, not new ones", x=0.01, ha="left",
                 fontweight="bold", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(HERE / "feedback_agreement.png")
    plt.close(fig)


def loss_figure():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), dpi=150, sharey=True)
    for ax, key, title in ((axes[0], "feedback/starred_nll", "Starred phrases (trained on)"),
                           (axes[1], "eval/weimar_val_loss", "Weimar validation")):
        ax.axhline(0, color=INK2, lw=1, ls="--")
        for run, color in zip(RUNS.values(), SERIES):
            ep = [r["epoch"] for r in run["epochs"]]
            y = [r[key] - run["epochs"][0][key] for r in run["epochs"]]
            n = run["n_starred"]
            ax.plot(ep, y, color=color, lw=2, marker="o", ms=6, mec="white", mew=1.5,
                    label=f"{run['n_pairs']} choices, {n} starred phrase{'s' if n > 1 else ''}")
        ax.set_title(title)
        ax.set(xlabel="Epoch", xticks=range(5))
    axes[0].set_ylabel("Change in loss (nats/token)")
    axes[1].legend(loc="lower left", fontsize=9)
    fig.suptitle("The model fits the starred phrases; its jazz loss stays flat", x=0.01, ha="left",
                 fontweight="bold", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(HERE / "feedback_losses.png")
    plt.close(fig)


if __name__ == "__main__":
    agreement_figure()
    loss_figure()
    print("wrote", HERE / "feedback_agreement.png", "and", HERE / "feedback_losses.png")
