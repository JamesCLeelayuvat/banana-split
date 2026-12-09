"""Chord fit: hand-built phrases with known answers."""
import pytest

from src.eval import chord_fit as CF


def phrase(notes, chords=("C7",) * 16):
    """notes: (pitch, onset, dur) tuples, onsets in ticks (12 per beat)."""
    return {"phrase_id": "p", "bars": 4, "chords": list(chords),
            "notes": [{"pitch": p, "onset": o, "dur": d} for p, o, d in notes]}


def test_strong_beats_only_count_beats_1_and_3():
    # C7 tones: C E G Bb. Beat 1: C (tone), beat 2: D (not), beat 3: E (tone), beat 4: F (not)
    p = phrase([(60, 0, 12), (62, 12, 12), (64, 24, 12), (65, 36, 12)])
    assert CF.chord_tone_rate(p) == 1.0
    assert CF.chord_tone_rate(p, strong_beats=CF.ALL_BEATS) == 0.5


def test_offbeat_and_no_chord_notes_are_skipped():
    p = phrase([(61, 6, 6), (61, 0, 6)], chords=["NC"] * 4 + ["C7"] * 12)
    assert CF.chord_tone_rate(p) is None          # the on-beat note is over NC
    assert CF._beat_counts(p, CF.STRONG_BEATS) == (0, 0)


def test_chord_changes_are_followed():
    # bar 1 Dm7 (D F A C), bar 2 G7 (G B D F): A on bar 1 beat 1, B on bar 2 beat 1
    p = phrase([(69, 0, 12), (71, 48, 12)], chords=["Dm7"] * 4 + ["G7"] * 4 + ["C7"] * 8)
    assert CF.chord_tone_rate(p) == 1.0


def test_approach_rate():
    # Db -> C resolves (half step into a tone); D -> E resolves (whole step); A -> F# hangs
    p = phrase([(61, 0, 6), (60, 6, 6), (62, 12, 6), (64, 18, 6), (69, 24, 6), (66, 30, 6)])
    assert CF._approach_counts(p) == (2, 3)
    assert CF.approach_rate(p) == pytest.approx(2 / 3)
    assert CF.approach_rate(phrase([(60, 0, 6), (64, 6, 6)])) is None   # no non-chord tones


def test_approach_needs_the_next_note_soon():
    late = phrase([(61, 0, 6), (60, 6 + 13, 6)])   # 13 ticks of rest before the resolution
    assert CF._approach_counts(late) == (0, 1)


def test_evaluate_pools_notes_and_brackets_the_rate():
    good = phrase([(60, 0, 12), (64, 24, 12)])      # 2/2 strong-beat tones
    bad = phrase([(61, 0, 12)])                     # 0/1
    r = CF.evaluate([good, bad], n_boot=200)
    assert r["n_phrases"] == 2
    assert r["strong_ct"]["rate"] == pytest.approx(2 / 3)   # pooled, not mean of 1.0 and 0.0
    assert r["strong_ct"]["n"] == 3
    assert r["strong_ct"]["lo"] <= r["strong_ct"]["rate"] <= r["strong_ct"]["hi"]
    assert r["beat_1"]["rate"] == pytest.approx(1 / 2)     # C on good's beat 1, C# on bad's
    assert r["beat_3"]["rate"] == 1.0 and r["beat_2"]["n"] == 0
    assert CF.evaluate([])["strong_ct"]["rate"] is None


def test_load_source_reads_samples_json(tmp_path):
    f = tmp_path / "samples.json"
    f.write_text('[{"notes": [], "chords": ["C7"]}, {"notes": [], "chords": ["C7"]}]')
    assert len(CF.load_source(str(f))) == 2
    assert len(CF.load_source(str(tmp_path))) == 2


def test_anticipation_counts_only_held_notes():
    # bar 1 C7, bar 2 F7 (F A C Eb). A held across the barline, 6 ticks early: counts for F7
    chords = ["C7"] * 4 + ["F7"] * 4 + ["C7"] * 8
    held = phrase([(69, 42, 12)], chords)
    assert CF.chord_tone_rate(held) is None                        # off the beat: not counted
    assert CF.chord_tone_rate(held, anticipation=6) == 1.0         # A is a tone of F7, not C7
    ends_on_beat = phrase([(69, 42, 6)], chords)                   # ordinary off-beat eighth
    assert CF.chord_tone_rate(ends_on_beat, anticipation=6) is None
    too_early = phrase([(69, 36 + 1, 20)], chords)                 # 11 ticks early
    assert CF.chord_tone_rate(too_early, anticipation=6) is None


def test_anticipation_past_the_phrase_end_is_skipped():
    p = phrase([(60, 16 * 12 - 6, 12)])                            # into a 17th beat
    assert CF._beat_counts(p, CF.ALL_BEATS, anticipation=6) == (0, 0)


def test_anticipation_zero_matches_the_caption_feature():
    from src.captions.features import chord_tone_rate as feature
    p = phrase([(60, 0, 12), (62, 12, 12), (61, 24, 12), (64, 42, 12)])
    assert CF.chord_tone_rate(p, CF.ALL_BEATS) == feature(p)
    assert CF.chord_tone_rate(p) == feature(p, beats=(0, 2))
