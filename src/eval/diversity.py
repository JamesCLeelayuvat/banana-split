"""Diversity and copying: is the output varied, and is it the model's own?

Per set of phrases (pooled over all its notes):

    pc_entropy      entropy (bits) of the pitch-class histogram. Max log2(12) = 3.58.
                    Depends on the keys in the set, so only compare sets over the same changes.
    rel_pc_entropy  the same with each pitch taken relative to its chord's root, so it measures
                    note choice against the harmony (low = the same few chord degrees every time).
    rhythm_entropy  entropy (bits) of onset positions within the bar (48 ticks). Max 5.58.
                    Low = the same rhythm over and over (e.g. only straight eighths).
    copied_*        longest run of consecutive notes a phrase shares with any training phrase
                    (see TrainIndex): median, 95th percentile, max, and the share of phrases with
                    a run of at least COPY_ALERT notes. High = memorization.

Real test phrases are the reference for every number: real players reuse licks too, so a
copied run is only a problem if the model's runs are clearly longer than theirs.

Usage:
    python -m src.eval.diversity test outputs/eval/full.json outputs/eval/chords.json
    python -m src.eval.diversity outputs/eval/full.json --index train --json out.json
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from src.captions.features import TICKS_PER_BEAT, _chord_at
from src.eval.eval_sets import load_source

TICKS_PER_BAR = 4 * TICKS_PER_BEAT
COPY_ALERT = 8  # a run of this many notes is flagged (two bars of busy eighths is 16)


# ---------------------------------------------------------------- entropy

def entropy(counts) -> float:
    """Shannon entropy in bits of a histogram (Counter or array); 0 for an empty one."""
    c = np.array(list(counts.values()) if isinstance(counts, dict) else counts, float)
    c = c[c > 0]
    if not len(c):
        return 0.0
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def pitch_class_entropy(phrases: list[dict]) -> float:
    return entropy(Counter(n["pitch"] % 12 for p in phrases for n in p["notes"]))


def relative_pitch_class_entropy(phrases: list[dict]) -> float:
    """Pitch class relative to the root of the chord under the note (NC notes skipped)."""
    counts = Counter()
    for p in phrases:
        for n in p["notes"]:
            chord = _chord_at(p, n["onset"])
            if chord is not None:
                counts[(n["pitch"] - chord[0]) % 12] += 1
    return entropy(counts)


def rhythm_entropy(phrases: list[dict]) -> float:
    return entropy(Counter(n["onset"] % TICKS_PER_BAR for p in phrases for n in p["notes"]))


# ---------------------------------------------------------------- copying

def steps(phrase: dict) -> list[tuple[int, int]]:
    """(interval, inter-onset ticks) between consecutive notes. Transposition-free on purpose:
    training transposes every phrase, so a lick copied in another key still counts."""
    notes = phrase["notes"]
    return [(b["pitch"] - a["pitch"], b["onset"] - a["onset"]) for a, b in zip(notes, notes[1:])]


class TrainIndex:
    """Finds the longest run of notes a phrase shares with any indexed (training) phrase.

    A run of L+1 notes = L consecutive equal steps (interval and rhythm). Runs shorter than k
    steps are checked against sets of all 1..k-1 step n-grams; longer ones by seed-and-extend
    from an index of every k-step n-gram, which is exact and keeps memory to one entry per
    training note."""

    def __init__(self, phrases: list[dict], k: int = 4):
        self.k = k
        self.seqs = [steps(p) for p in phrases]
        self.short = [set() for _ in range(k)]           # short[L] = all L-step n-grams
        self.seeds = defaultdict(list)                   # k-gram -> [(phrase idx, position)]
        for j, s in enumerate(self.seqs):
            for L in range(1, k):
                self.short[L].update(tuple(s[i:i + L]) for i in range(len(s) - L + 1))
            for i in range(len(s) - k + 1):
                self.seeds[tuple(s[i:i + k])].append((j, i))

    def longest_steps(self, s: list[tuple[int, int]]) -> int:
        best = 0
        for L in range(1, self.k):
            if not any(tuple(s[i:i + L]) in self.short[L] for i in range(len(s) - L + 1)):
                return best
            best = L
        for i in range(len(s) - self.k + 1):
            for j, pos in self.seeds.get(tuple(s[i:i + self.k]), ()):
                t, m = self.seqs[j], self.k
                while i + m < len(s) and pos + m < len(t) and s[i + m] == t[pos + m]:
                    m += 1
                best = max(best, m)
                if best == len(s):
                    return best
        return best


def longest_copied_run(phrase: dict, train_index: TrainIndex) -> int:
    """Length in notes of the longest run shared with a training phrase (1 = nothing shared
    beyond a single note; 0 for an empty phrase)."""
    if not phrase["notes"]:
        return 0
    return train_index.longest_steps(steps(phrase)) + 1


# ---------------------------------------------------------------- per set

def evaluate(phrases: list[dict], train_index: TrainIndex | None = None) -> dict:
    out = {"n_phrases": len(phrases),
           "pc_entropy": pitch_class_entropy(phrases),
           "rel_pc_entropy": relative_pitch_class_entropy(phrases),
           "rhythm_entropy": rhythm_entropy(phrases)}
    if train_index is not None:
        runs = np.array([longest_copied_run(p, train_index) for p in phrases])
        if len(runs):
            out.update(copied_median=float(np.median(runs)),
                       copied_p95=float(np.percentile(runs, 95)), copied_max=int(runs.max()),
                       copied_alert=float((runs >= COPY_ALERT).mean()))
    return out


def print_table(results: dict) -> None:
    width = max(len(s) for s in results) + 2
    cols = [("pc_entropy", "PC ent", ".2f"), ("rel_pc_entropy", "rel-PC ent", ".2f"),
            ("rhythm_entropy", "rhythm ent", ".2f"), ("copied_median", "copy med", ".0f"),
            ("copied_p95", "copy p95", ".0f"), ("copied_max", "copy max", "d"),
            ("copied_alert", f"run>={COPY_ALERT}", ".0%")]
    print(f"{'source':<{width}}{'phrases':>8}" + "".join(f"{h:>12}" for _, h, _ in cols))
    for src, r in results.items():
        cells = "".join(f"{r[k]:>12{f}}" if k in r else f"{'-':>12}" for k, _, f in cols)
        print(f"{src:<{width}}{r['n_phrases']:>8}{cells}")
    print("(entropy in bits: pitch class max 3.58, rhythm max 5.58; copy = longest run of notes "
          "shared with a training phrase)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sources", nargs="+", help="split name, phrases .json, or directory")
    ap.add_argument("--index", default="train", help="phrases to check copying against "
                                                     "('none' to skip)")
    ap.add_argument("--json", help="also write the results here")
    args = ap.parse_args()

    index = None if args.index == "none" else TrainIndex(load_source(args.index))
    results = {src: evaluate(load_source(src), index) for src in args.sources}
    print_table(results)
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
