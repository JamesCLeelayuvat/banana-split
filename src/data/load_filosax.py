"""Load Filosax saxophone parts (data/raw/filosax/), for decoder pre-training.

Only the annotation files are read, so the audio can be left out of data/raw/filosax:

    filosax/
      Backing/<NN>/annotations.jams            per tune: title, bar/beat grid, chords, sections
      Participant <P>/<NN>/annotations.json    per player and tune: the transcribed notes

Output matches load_weimar.load_solos(), one "solo" per (tune, player), the whole recording:
    {
      "solo_id": "filosax_<NN>_p<P>",
      "notes":   [{"pitch": int, "onset": float, "dur": float}, ...],  # beats, sorted by onset
      "chords":  [str, ...],      # one symbol per beat, in Weimar-style spelling for chords.parse
      "meta":    {"performer", "instrument", "style", "tempo", "title", "tune", "participant",
                  "source", ...},
    }

How the annotations are turned into that:
- Onsets come from the score annotation, not the performed time: a note in bar b at rhythmic
  position r (in 1/24ths of a beat) sits at beat 4*(b-1) + r/24, and lasts
  s_rhythmic_duration/24 beats. Bar 1 is the first bar of the recording, so beat 0 is a downbeat.
- Grace notes are dropped: they have no rhythmic value of their own.
- `bar_types` keeps notes by section: 0 head (the written melody), 1 written solo (a
  transcribed solo the player read), 2 improvised solo. Phrases that end up mostly rest because
  their notes were filtered out are dropped later by phrases.cut_phrases.
- Chords come from the tune's .jams: its "beat" annotation lists every downbeat (value 1) and
  every mid-bar chord change (value = beat in the bar), and each "chord" observation shares its
  time with one of those. Chords are forward-filled to every beat; beats before the first chord
  are "NC". Harte symbols ("C#:7(b9)", "Bb:min7") are re-spelled ("C#7b9", "Bb-7").
- Every tune is in 4/4. A note outside the 4/4 grid (rhythmic position >= 96) or a beat value
  above 4 drops the part with a message rather than shifting the bar lines.
"""
from __future__ import annotations

import json
import re
from bisect import bisect_left
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HOME = ROOT / "data" / "raw" / "filosax"
BEATS_PER_BAR = 4
TICKS_PER_BEAT = 24  # Filosax's crochet_num
NO_CHORD = "NC"
BAR_TYPES = (0, 1, 2)  # head, written solo, improvised solo

# Harte shorthands -> suffixes chords.parse understands
_HARTE = {
    "": "", "maj": "", "min": "-", "aug": "+", "dim": "o",
    "maj7": "j7", "min7": "-7", "7": "7", "dim7": "o7", "hdim7": "m7b5", "minmaj7": "-j7",
    "maj6": "6", "min6": "-6", "9": "9", "maj9": "j9", "min9": "-9",
    "11": "11", "min11": "-11", "13": "13", "maj13": "j13", "min13": "-13",
    "sus2": "sus", "sus4": "sus",
}
_HARTE_RE = re.compile(r"^([^:/(]+)(?::([^/(]*))?(\([^)]*\))?(/.*)?$")


def harte_to_symbol(harte: str) -> str:
    """JAMS/Harte chord label -> lead-sheet spelling for chords.parse ("N" -> "NC")."""
    s = harte.strip()
    if s in ("", "N", "X"):
        return NO_CHORD
    m = _HARTE_RE.match(s)
    if not m:
        return s
    root, shorthand, ext, _bass = m.groups()
    suffix = _HARTE.get(shorthand or "", shorthand or "")
    if ext:  # extensions/alterations, e.g. (b9,#11) -> b9#11, which parse reads as 7alt
        suffix += ext.strip("()").replace(",", "").replace("*", "")
    return root + suffix


def _load_grid(jams_path: Path) -> tuple[str, list[str]] | None:
    """Tune title and one chord symbol per beat, or None if the grid is not 4/4."""
    doc = json.loads(jams_path.read_text(encoding="utf-8"))
    title = doc.get("file_metadata", {}).get("title", jams_path.parent.name)
    by_ns = {}
    for ann in doc["annotations"]:
        by_ns.setdefault(ann["namespace"], ann["data"])
    beats, chords = by_ns.get("beat", []), by_ns.get("chord", [])
    if not beats:
        return None

    times, positions, bar = [], [], 0
    for obs in sorted(beats, key=lambda o: o["time"]):
        value = int(obs["value"])
        if not 1 <= value <= BEATS_PER_BAR:
            return None
        if value == 1:
            bar += 1
        times.append(obs["time"])
        positions.append((bar - 1) * BEATS_PER_BAR + value - 1 if bar else None)

    changes = {}
    for obs in chords:
        i = bisect_left(times, obs["time"] - 1e-3)  # chord times are copied from beat times
        if i < len(times) and abs(times[i] - obs["time"]) < 0.05 and positions[i] is not None:
            changes[positions[i]] = harte_to_symbol(str(obs["value"]))

    per_beat, current = [], NO_CHORD
    for beat in range(bar * BEATS_PER_BAR):
        current = changes.get(beat, current)
        per_beat.append(current)
    return title, per_beat


def _load_part(json_path: Path, bar_types) -> list[dict] | None:
    """Notes of one sax part in beats, or None if a note is off the 4/4 grid."""
    raw = json.loads(json_path.read_text(encoding="utf-8"))["notes"]
    notes = []
    for n in raw:
        if n.get("is_grace") or n.get("bar_type", 2) not in bar_types:
            continue
        per_beat = n.get("crochet_num", TICKS_PER_BEAT)
        pos = n["s_rhythmic_position"]
        if pos >= BEATS_PER_BAR * per_beat:
            return None
        notes.append({
            "pitch": int(n["midi_pitch"]),
            "onset": (n["bar_num"] - 1) * BEATS_PER_BAR + pos / per_beat,
            "dur": n["s_rhythmic_duration"] / per_beat,
            "_tempo": n.get("tempo"),
        })
    notes.sort(key=lambda n: (n["onset"], n["pitch"]))
    return notes


def load_solos(data_home: str | Path = DEFAULT_HOME, bar_types=BAR_TYPES,
               verbose: bool = True) -> list[dict]:
    """Return one solo dict per (tune, participant): {"solo_id", "notes", "chords", "meta"}."""
    home = Path(data_home)
    if not home.is_absolute() and not home.exists():
        home = ROOT / home
    backing = home / "Backing"
    if not backing.is_dir():
        raise FileNotFoundError(f"Filosax not found: expected {backing} (and 'Participant N' folders)")

    grids = {}
    for jams_path in sorted(backing.glob("*/annotations.jams")):
        grid = _load_grid(jams_path)
        if grid is None:
            if verbose:
                print(f"load_filosax: skipped tune {jams_path.parent.name}: beat grid not 4/4")
            continue
        grids[jams_path.parent.name] = grid

    solos, skipped = [], []
    for part_dir in sorted(home.glob("Participant */")):
        participant = int(part_dir.name.split()[-1])
        for json_path in sorted(part_dir.glob("*/annotations.json")):
            tune = json_path.parent.name
            if tune not in grids:
                skipped.append((tune, participant, "no chord grid"))
                continue
            notes = _load_part(json_path, bar_types)
            if notes is None:
                skipped.append((tune, participant, "note off the 4/4 grid"))
                continue
            if not notes:
                continue
            title, chords = grids[tune]
            last_beat = int(max(n["onset"] for n in notes)) + 1
            n_beats = -(-last_beat // BEATS_PER_BAR) * BEATS_PER_BAR  # whole bars
            if len(chords) < n_beats:
                chords = chords + [chords[-1] if chords else NO_CHORD] * (n_beats - len(chords))
            tempos = sorted(n.pop("_tempo") or 0.0 for n in notes)
            solos.append({
                "solo_id": f"filosax_{tune}_p{participant}",
                "notes": notes,
                "chords": chords,
                "meta": {
                    "performer": f"Filosax participant {participant}",
                    "instrument": "ts",
                    "style": None,
                    "tempo": tempos[len(tempos) // 2],
                    "title": title,
                    "tune": tune,
                    "participant": participant,
                    "signature": "4/4",
                    "source": "filosax",
                },
            })

    if verbose:
        n_notes = sum(len(s["notes"]) for s in solos)
        print(f"load_filosax: {len(solos)} parts from {len(grids)} tunes, {n_notes} notes")
        for tune, p, why in skipped:
            print(f"  skipped tune {tune} participant {p}: {why}")
    return solos


if __name__ == "__main__":
    import sys

    solos = load_solos(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_HOME)
    if solos:
        s = solos[0]
        print(s["solo_id"], "-", s["meta"]["title"])
        print("  first notes:", s["notes"][:3])
        print("  first chords:", s["chords"][:8])
