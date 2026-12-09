"""Chord fit: do the notes fit the changes?

Two measurements, each pooled over every phrase in a set (so long phrases count for more notes,
not more weight per phrase), with a 95% bootstrap interval over phrases:

    strong_ct   share of notes starting exactly on beat 1 or 3 that are chord tones of that
                beat's chord. Same definition as the caption feature (features.chord_tone_rate),
                so captions and evaluation can't disagree about what "inside" means.
    beat_ct     the same over all four beats.
    beat_1..4   the same for each beat on its own (beat_1 = the downbeat).
    approach    share of non-chord tones that resolve by step (1 or 2 semitones) to a chord tone
                of the next note's chord, with the next note starting within a beat of this one
                ending. High = tension that goes somewhere; low = wrong notes left hanging.

Anticipations (--anticipation TICKS, default 0 = off): players often land the chord tone an
eighth early and hold it across the beat. A note that starts up to TICKS before a beat AND is
still sounding on the beat is counted for that beat, against that beat's chord. The "still
sounding" part is what separates an anticipation from an ordinary off-beat eighth that ends at
the beat; 6 ticks = an eighth note. The default stays 0 so the numbers match the caption feature.

Notes over NC (no chord) are skipped. A random pitch class is a chord tone 4/12 = 33% of the
time, so strong_ct near 0.33 means the model ignores the chords.

Usage:
    python -m src.eval.chord_fit test outputs/samples/demo/samples.json
    python -m src.eval.chord_fit test outputs/samples/*/samples.json --json outputs/chord_fit.json
    python -m src.eval.chord_fit test outputs/eval/full.json --anticipation 6

Each source is a split name (train / val / test: real phrases, the ceiling), a .json file of
phrases (generate.py's samples.json, an eval_sets file, a data/phrases file), or a directory.
For a fair comparison, generate over the test phrases' own chords (src.eval.eval_sets).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.captions.features import TICKS_PER_BEAT, _chord_at
from src.data.chords import chord_tones
from src.eval.eval_sets import load_source

STRONG_BEATS = (0, 2)   # beats 1 and 3 of the bar
ALL_BEATS = (0, 1, 2, 3)
CHANCE = 4 / 12         # a random pitch class lands on one of the 4 chord tones


# ---------------------------------------------------------------- per phrase

def beat_of(note: dict, anticipation: int = 0) -> int | None:
    """The beat (index from the phrase start) a note counts for, or None if it's off the beat.

    On the beat: its own beat. With anticipation > 0, a note starting up to that many ticks
    before a beat and still sounding on it counts for that beat."""
    onset = note["onset"]
    if onset % TICKS_PER_BEAT == 0:
        return onset // TICKS_PER_BEAT
    next_beat = onset // TICKS_PER_BEAT + 1
    boundary = next_beat * TICKS_PER_BEAT
    if boundary - onset <= anticipation and onset + note["dur"] > boundary:
        return next_beat
    return None


def _beat_counts(phrase: dict, beats, anticipation: int = 0) -> tuple[int, int]:
    """(chord tones, notes) among notes that count for one of `beats` (beat-in-bar) and have a
    chord there."""
    hits = total = 0
    for n in phrase["notes"]:
        beat = beat_of(n, anticipation)
        if beat is None or beat >= len(phrase["chords"]) or beat % 4 not in beats:
            continue  # off the beat, anticipating past the phrase end, or another beat
        chord = _chord_at(phrase, beat * TICKS_PER_BEAT)
        if chord is None:
            continue
        total += 1
        hits += n["pitch"] % 12 in chord_tones(*chord)
    return hits, total


def _approach_counts(phrase: dict, max_step: int = 2, max_gap: int = TICKS_PER_BEAT
                     ) -> tuple[int, int]:
    """(resolved, non-chord tones). The last note of a phrase can't resolve and isn't counted."""
    notes = phrase["notes"]
    resolved = total = 0
    for n, nxt in zip(notes, notes[1:]):
        chord = _chord_at(phrase, n["onset"])
        if chord is None or n["pitch"] % 12 in chord_tones(*chord):
            continue
        total += 1
        nxt_chord = _chord_at(phrase, nxt["onset"])
        close = nxt["onset"] - (n["onset"] + n["dur"]) <= max_gap
        if (nxt_chord is not None and close and 1 <= abs(nxt["pitch"] - n["pitch"]) <= max_step
                and nxt["pitch"] % 12 in chord_tones(*nxt_chord)):
            resolved += 1
    return resolved, total


def chord_tone_rate(phrase: dict, strong_beats=STRONG_BEATS, anticipation: int = 0
                    ) -> float | None:
    """Share of notes on `strong_beats` that are chord tones (None if there are none). With
    anticipation=0 this is exactly the caption feature features.chord_tone_rate."""
    hits, total = _beat_counts(phrase, strong_beats, anticipation)
    return hits / total if total else None


def approach_rate(phrase: dict, max_step: int = 2) -> float | None:
    """Share of non-chord tones that resolve by step to a chord tone (None if there are none)."""
    hits, total = _approach_counts(phrase, max_step)
    return hits / total if total else None


# ---------------------------------------------------------------- per set

def _pooled(counts: np.ndarray, n_boot: int, rng: np.random.Generator) -> dict:
    """counts: [n_phrases, 2] of (hits, total). Pooled rate + bootstrap 95% CI over phrases."""
    hits, total = counts.sum(0)
    if total == 0:
        return {"rate": None, "lo": None, "hi": None, "n": 0}
    idx = rng.integers(0, len(counts), (n_boot, len(counts)))
    boot = counts[idx].sum(1)                          # [n_boot, 2]
    boot = boot[boot[:, 1] > 0]
    rates = boot[:, 0] / boot[:, 1]
    return {"rate": float(hits / total), "lo": float(np.percentile(rates, 2.5)),
            "hi": float(np.percentile(rates, 97.5)), "n": int(total)}


def evaluate(phrases: list[dict], n_boot: int = 1000, seed: int = 0, anticipation: int = 0
             ) -> dict:
    """Pooled chord-fit metrics for a set of phrases."""
    rng = np.random.default_rng(seed)
    out = {"n_phrases": len(phrases), "anticipation": anticipation}
    for name, fn in (("strong_ct", lambda p: _beat_counts(p, STRONG_BEATS, anticipation)),
                     ("beat_ct", lambda p: _beat_counts(p, ALL_BEATS, anticipation)),
                     ("approach", _approach_counts)):
        counts = np.array([fn(p) for p in phrases], dtype=float).reshape(-1, 2)
        out[name] = _pooled(counts, n_boot, rng)
    for b in ALL_BEATS:  # beat_1 is the downbeat
        counts = np.array([_beat_counts(p, (b,), anticipation) for p in phrases],
                          dtype=float).reshape(-1, 2)
        out[f"beat_{b + 1}"] = _pooled(counts, n_boot, rng)
    return out


# ---------------------------------------------------------------- CLI

def _fmt(m: dict) -> str:
    if m["rate"] is None:
        return f"{'-':>20}"
    return f"{m['rate']:6.1%} [{m['lo']:5.1%},{m['hi']:6.1%}]"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sources", nargs="+", help="split name, phrases .json, or directory")
    ap.add_argument("--json", help="also write the results here")
    ap.add_argument("--boot", type=int, default=1000, help="bootstrap resamples")
    ap.add_argument("--anticipation", type=int, default=0,
                    help="ticks before a beat a held note may start and still count (6 = 8th)")
    args = ap.parse_args()

    results = {src: evaluate(load_source(src), args.boot, anticipation=args.anticipation)
               for src in args.sources}
    print_table(results)
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=1))


def print_table(results: dict) -> None:
    width = max(len(s) for s in results) + 2
    print(f"{'source':<{width}}{'phrases':>8}  {'strong-beat CT (1,3)':>21}  "
          f"{'all-beat CT':>21}  {'approach resolves':>21}")
    for src, r in results.items():
        print(f"{src:<{width}}{r['n_phrases']:>8}  {_fmt(r['strong_ct']):>21}  "
              f"{_fmt(r['beat_ct']):>21}  {_fmt(r['approach']):>21}")
    print("\nchord-tone rate by beat (beat 1 = downbeat)")
    print(f"{'source':<{width}}" + "".join(f"{f'beat {b}':>10}" for b in (1, 2, 3, 4)))
    for src, r in results.items():
        cells = [r[f"beat_{b}"]["rate"] for b in (1, 2, 3, 4)]
        print(f"{src:<{width}}" + "".join(f"{c:>10.1%}" if c is not None else f"{'-':>10}"
                                          for c in cells))
    antic = {r.get("anticipation", 0) for r in results.values()}
    note = f"; anticipations up to {max(antic)} ticks counted" if max(antic, default=0) else ""
    print(f"\n(chance for chord tones: {CHANCE:.1%}; brackets are 95% bootstrap intervals{note})")


if __name__ == "__main__":
    main()
