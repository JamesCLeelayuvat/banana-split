"""Load POP909 melodies (data/raw/pop909/), for decoder pre-training on non-jazz data.

POP909 (MIT license, github.com/music-x-lab/POP909-Dataset): 909 pop songs, each a folder
    <NNN>/<NNN>.mid         tracks MELODY (the lead line), BRIDGE and PIANO
    <NNN>/beat_midi.txt     one row per beat: time (s), beat flag, downbeat flag (1 = bar start)
    <NNN>/chord_midi.txt    start (s), end (s), Harte chord ("B:maj", "G:min7", "N")
data_home may be the folder holding the song folders or the cloned repo (with POP909/ inside).

Output matches load_weimar.load_solos(). The beat and downbeat annotations are estimated, and
many songs have stretches where bars are not 4 beats long (a pickup, a 2-beat bar, a downbeat
off by a beat). Cutting phrases across those would put bar lines in the wrong place, so each
song is split into segments: maximal runs of consecutive 4-beat bars, at least `min_bars` long.
Each segment is one "solo" (about 92% of all bars are kept):
    {
      "solo_id": "pop909_<NNN>_s<k>",
      "notes":   [{"pitch", "onset", "dur"}],  # beats from the segment's first downbeat
      "chords":  [str, ...],                    # one per beat
      "meta":    {"song", "tempo", "style": "pop", "instrument": "melody", "source": "pop909", ...},
    }

- Note times in seconds are mapped to beats by linear interpolation on the beat grid, like the
  Weimar loader does for durations; phrases.quantize then snaps them to 12 ticks per beat.
- The MELODY track is made monophonic: of notes starting together the highest is kept, and a
  note still sounding when the next starts is cut there.
- The chord on each beat is the chord_midi.txt label sounding just after the beat.
"""
from __future__ import annotations

from bisect import bisect_right
from pathlib import Path

from src.data.chords import harte_to_symbol

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HOME = ROOT / "data" / "raw" / "pop909"
BEATS_PER_BAR = 4
NO_CHORD = "NC"


def _rows(path: Path) -> list[list[str]]:
    return [line.split() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _to_beats(t: float, grid: list[float]) -> float:
    """Seconds -> beat index (fractional), interpolating on the grid and extrapolating at ends."""
    i = min(max(bisect_right(grid, t) - 1, 0), len(grid) - 2)
    return i + (t - grid[i]) / (grid[i + 1] - grid[i])


def _segments(downbeat: list[int], min_bars: int) -> list[tuple[int, int]]:
    """(first beat, bars) of each maximal run of consecutive 4-beat bars."""
    downs = [i for i, d in enumerate(downbeat) if d]
    out, start, bars = [], None, 0
    for a, b in zip(downs, downs[1:]):
        if b - a == BEATS_PER_BAR:
            if start is None:
                start, bars = a, 0
            bars += 1
        else:
            if start is not None and bars >= min_bars:
                out.append((start, bars))
            start = None
    if start is not None and bars >= min_bars:
        out.append((start, bars))
    return out


def _melody(midi_path: Path) -> list[tuple[float, float, int]]:
    """Monophonic MELODY notes as (start s, end s, pitch)."""
    import symusic

    score = symusic.Score(str(midi_path), ttype="second")
    tracks = [t for t in score.tracks if t.name.strip().upper() == "MELODY"]
    if not tracks:
        return []
    notes = sorted(((n.time, n.end, n.pitch) for n in tracks[0].notes), key=lambda n: (n[0], -n[2]))
    mono = []
    for start, end, pitch in notes:
        if mono and abs(start - mono[-1][0]) < 1e-4:
            continue  # same onset: the higher note (sorted first) is kept
        if mono and mono[-1][1] > start:
            mono[-1] = (mono[-1][0], start, mono[-1][2])
        mono.append((start, end, pitch))
    return mono


def _load_song(song_dir: Path, min_bars: int) -> list[dict]:
    song = song_dir.name
    beat_rows = _rows(song_dir / "beat_midi.txt")
    if len(beat_rows) < 2:
        return []
    grid = [float(r[0]) for r in beat_rows]
    downbeat = [float(r[2]) == 1 for r in beat_rows]
    chord_rows = _rows(song_dir / "chord_midi.txt")
    chord_starts = [float(r[0]) for r in chord_rows]
    chord_labels = [harte_to_symbol(r[2]) if len(r) > 2 else NO_CHORD for r in chord_rows]

    def chord_at(t: float) -> str:
        i = bisect_right(chord_starts, t + 1e-3) - 1
        if i < 0 or t >= float(chord_rows[i][1]):
            return NO_CHORD
        return chord_labels[i]

    notes = [(_to_beats(s, grid), _to_beats(e, grid), p) for s, e, p in _melody(song_dir / f"{song}.mid")]
    spb = sorted(b - a for a, b in zip(grid, grid[1:]))[len(grid) // 2]  # median seconds per beat

    solos = []
    for k, (b0, bars) in enumerate(_segments(downbeat, min_bars)):
        b1 = b0 + bars * BEATS_PER_BAR
        seg = [{"pitch": int(p), "onset": on - b0, "dur": min(off, b1) - on}
               for on, off, p in notes if b0 - 1e-3 <= on < b1]
        if not seg:
            continue
        solos.append({
            "solo_id": f"pop909_{song}_s{k}",
            "notes": seg,
            "chords": [chord_at(grid[b]) for b in range(b0, b1)],
            "meta": {"performer": None, "instrument": "melody", "style": "pop",
                     "tempo": 60.0 / spb, "title": song, "song": song, "signature": "4/4",
                     "source": "pop909"},
        })
    return solos


def load_solos(data_home: str | Path = DEFAULT_HOME, min_bars: int = 4,
               verbose: bool = True) -> list[dict]:
    """Return one solo dict per regular 4/4 segment of every song."""
    home = Path(data_home)
    if not home.is_absolute() and not home.exists():
        home = ROOT / home
    if (home / "POP909").is_dir():  # the cloned repo
        home = home / "POP909"
    song_dirs = sorted(d for d in home.glob("[0-9][0-9][0-9]") if d.is_dir())
    if not song_dirs:
        raise FileNotFoundError(f"POP909 not found: no song folders (001, 002, ...) in {home}")

    solos = []
    for d in song_dirs:
        solos += _load_song(d, min_bars)
    if verbose:
        n_songs = len({s["meta"]["song"] for s in solos})
        n_bars = sum(len(s["chords"]) for s in solos) // BEATS_PER_BAR
        n_notes = sum(len(s["notes"]) for s in solos)
        print(f"load_pop909: {len(solos)} segments from {n_songs}/{len(song_dirs)} songs, "
              f"{n_bars} bars, {n_notes} notes")
    return solos


if __name__ == "__main__":
    import sys

    solos = load_solos(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_HOME)
    s = solos[0]
    print(s["solo_id"], "tempo", round(s["meta"]["tempo"]))
    print("  first notes:", s["notes"][:3])
    print("  first chords:", s["chords"][:8])
