"""Piano rolls of the README demo phrases, drawn from docs/audio/demo_phrases.json.

Run: python docs/figures/make_demo_figure.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
PHRASES = json.loads((HERE.parent / "audio" / "demo_phrases.json").read_text(encoding="utf-8"))
NOTE, INK, INK2, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"
TICKS_PER_BEAT, BEATS_PER_BAR = 12, 4
BAR = TICKS_PER_BEAT * BEATS_PER_BAR

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
                     "axes.edgecolor": GRID, "xtick.color": INK2, "ytick.color": INK2})

pitches = [n["pitch"] for p in PHRASES for n in p["notes"]]
lo, hi = min(pitches) - 3, max(pitches) + 3
fig, axes = plt.subplots(2, 2, figsize=(10, 5.4), dpi=150, sharex=True, sharey=True)
for ax, p in zip(axes.flat, PHRASES):
    for n in p["notes"]:
        ax.barh(n["pitch"], n["dur"] - 0.6, left=n["onset"], height=1.3, color=NOTE)
    bars = len(p["chords"]) // BEATS_PER_BAR
    for b in range(bars):
        ax.axvline(b * BAR, color=GRID, lw=1, zorder=0)
        ax.text(b * BAR + 2, hi - 0.5, p["chords"][b * BEATS_PER_BAR], color=INK2, fontsize=8, va="top")
    ax.set_title(f"“{p['text']}”", loc="left", fontsize=9, fontweight="bold")
    ax.set_xlim(0, bars * BAR)
    ax.set_ylim(lo, hi)
    ax.set_xticks([b * BAR for b in range(bars)], [f"bar {b + 1}" for b in range(bars)])
    ax.set_yticks([m for m in range(36, 97, 12) if lo <= m <= hi],
                  [f"C{m // 12 - 1}" for m in range(36, 97, 12) if lo <= m <= hi])
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(HERE / "demo_piano_roll.png")
