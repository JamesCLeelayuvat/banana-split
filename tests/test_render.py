"""Swing, backing and changes parsing (no FluidSynth needed)."""
from src import render
from src.generate import parse_changes
from src.tokens import remi

TPQ = render.TPQ


def test_parse_changes():
    assert parse_changes("Dm7 G7 | Cmaj7") == ["Dm7"] * 2 + ["G7"] * 2 + ["Cmaj7"] * 4
    assert parse_changes("| A7 | % |") == ["A7"] * 8
    assert parse_changes("C7 F7 G7") == ["C7", "C7", "F7", "G7"]


def test_swing_moves_offbeats_only():
    sw = lambda t: render._swing_tick(t, 2 / 3)
    assert [sw(x) for x in (0, TPQ // 2, TPQ)] == [0, 2 * TPQ // 3, TPQ]  # 8ths
    assert sw(TPQ // 3) == TPQ // 3                                        # triplet untouched
    assert render._swing_tick(TPQ // 2, 0.5) == TPQ // 2                   # 0.5 = straight


def test_backing_covers_solo_and_follows_chords():
    phrase = {"notes": [{"pitch": 67, "onset": i * 6, "dur": 6} for i in range(16)], "bars": 2}
    solo = remi.phrase_to_score(phrase, 160)
    chords = parse_changes("Dm7 G7 | Cmaj7")
    score = render.add_backing(solo, chords, 160, count_in=1)
    names = [t.name for t in score.tracks]
    assert names == ["Solo", "Bass", "Piano", "Drums"] and score.tracks[3].is_drum
    bass = score.tracks[1].notes
    # one bass note per beat of the 2 bars, plus the tag; downbeats are chord roots
    assert len(bass) == 2 * 4 + 1
    assert bass[0].pitch % 12 == 2 and bass[2].pitch % 12 == 7 and bass[4].pitch % 12 == 0
    assert bass[0].time == render.BAR  # after the count-in bar
    assert score.tracks[0].notes[0].time == render.BAR


def test_chunk_score_has_no_count_in_or_tag_and_walks_into_the_next_chord():
    from src.render import BASS_RANGE, TPQ, chunk_score
    chords = ["Dm7"] * 4 + ["G7"] * 4
    notes = [{"pitch": 62, "onset": 0, "dur": 6}, {"pitch": 67, "onset": 90, "dur": 60}]
    sc = chunk_score(notes, chords, 160, next_chord="Cmaj7", seed=1)
    solo, bass, piano, drums = sc.tracks
    end = 8 * TPQ
    assert sc.ticks_per_quarter == TPQ
    assert solo.notes[0].time == 0 and len(solo.notes) == 2
    assert solo.notes[1].time + solo.notes[1].duration <= end + 2 * TPQ + TPQ // 2  # tail cap
    assert all(n.time < end for t in (bass, piano, drums) for n in t.notes)
    assert all(n.pitch != 31 for n in drums.notes)                  # no sticks count-in
    assert len(bass.notes) == 8
    last = bass.notes[-1].pitch % 12
    assert last in (11, 1)                                          # half step into C


def test_trim_wav_cuts_and_fades(tmp_path):
    import wave

    import numpy as np

    from src.render import trim_wav
    f = tmp_path / "x.wav"
    with wave.open(str(f), "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(1000)
        w.writeframes((np.ones((5000, 2)) * 1000).astype(np.int16).tobytes())
    trim_wav(f, 2.0, fade=0.1)
    with wave.open(str(f)) as w:
        assert w.getnframes() == 2000 and w.getnchannels() == 2
        a = np.frombuffer(w.readframes(2000), dtype=np.int16).reshape(-1, 2)
    assert a[0, 0] == 1000 and a[-1, 0] == 0
