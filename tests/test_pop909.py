"""POP909 loader: 4/4 segmentation, beat mapping, monophonic melody and per-beat chords."""
import pytest
import symusic

from src.data.load_pop909 import _segments, load_solos

TPQ = 480  # 120 bpm: one beat = 0.5 s = 480 ticks


def write_song(root, downbeats, chords, notes, name="001"):
    """downbeats: one 0/1 per beat. chords: [(start s, end s, harte)]. notes: [(beat, beats, pitch)]."""
    d = root / name
    d.mkdir(parents=True)
    (d / "beat_midi.txt").write_text(
        "".join(f"{0.5 * i} {1.0 - i % 2} {float(db)}\n" for i, db in enumerate(downbeats)))
    (d / "chord_midi.txt").write_text("".join(f"{s}\t{e}\t{c}\n" for s, e, c in chords))
    score = symusic.Score(TPQ)
    score.tempos.append(symusic.Tempo(0, 120.0))
    for track_name, track_notes in (("MELODY", notes), ("PIANO", [(0, 4, 40)])):
        track = symusic.Track(track_name)
        for beat, beats, pitch in track_notes:
            track.notes.append(symusic.Note(int(beat * TPQ), int(beats * TPQ), pitch, 90))
        score.tracks.append(track)
    score.dump_midi(str(d / f"{name}.mid"))


def test_segments_are_runs_of_4_beat_bars():
    # 4 bars of 4, a 2-beat bar, then 4 more bars of 4 (closed by a final downbeat)
    downbeat = [1, 0, 0, 0] * 4 + [1, 0] + [1, 0, 0, 0] * 4 + [1]
    assert _segments(downbeat, min_bars=4) == [(0, 4), (18, 4)]
    assert _segments(downbeat, min_bars=5) == []


def test_load_song_maps_notes_and_chords(tmp_path):
    downbeat = [0] + [1, 0, 0, 0] * 5 + [1]  # one pickup beat, then 5 bars of 4/4
    chords = [(0.0, 0.5, "N"), (0.5, 4.5, "C:maj7"), (4.5, 10.5, "A:min7")]
    notes = [(1, 1, 60), (2, 0.5, 64), (2, 1, 67),   # 67 and 64 start together: keep 67
             (3, 2, 62), (4, 1, 65)]                  # 62 is cut where 65 starts
    write_song(tmp_path, downbeat, chords, notes)

    (s,) = load_solos(tmp_path, min_bars=4, verbose=False)
    assert s["solo_id"] == "pop909_001_s0" and s["meta"]["song"] == "001"
    assert round(s["meta"]["tempo"]) == 120
    got = [(n["pitch"], round(n["onset"], 3), round(n["dur"], 3)) for n in s["notes"]]
    assert got == [(60, 0.0, 1.0), (67, 1.0, 1.0), (62, 2.0, 1.0), (65, 3.0, 1.0)]
    assert s["chords"][:9] == ["Cj7"] * 8 + ["A-7"]
    assert len(s["chords"]) == 20  # 5 bars


def test_repo_folder_and_missing_data(tmp_path):
    write_song(tmp_path / "POP909", [1, 0, 0, 0] * 4 + [1], [(0.0, 8.5, "G:7")], [(0, 1, 70)])
    assert len(load_solos(tmp_path, verbose=False)) == 1  # the cloned repo layout
    with pytest.raises(FileNotFoundError):
        load_solos(tmp_path / "nope", verbose=False)
