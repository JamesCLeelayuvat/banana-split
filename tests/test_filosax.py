"""Filosax loader, tune-grouped splits and initializing a model from a pre-trained checkpoint."""
import json

import pytest
import torch

from src.data.chords import harte_to_symbol, parse
from src.data.load_filosax import load_solos
from src.data.phrases import split_by_solo
from src.model.solo_model import SoloModel
from src.train import init_from

SMALL = {"d_model": 32, "chord_encoder": {"layers": 1, "heads": 2},
         "decoder": {"layers": 1, "heads": 2, "ff_dim": 64}, "max_len": 64,
         "text_encoder": {"name": "unused"}}


def note(bar, pos, pitch, dur=12, bar_type=2, grace=0):
    return {"bar_num": bar, "s_rhythmic_position": pos, "s_rhythmic_duration": dur,
            "midi_pitch": pitch, "crochet_num": 24, "bar_type": bar_type, "is_grace": grace,
            "tempo": 120.0}


def write_filosax(root, beats, chords, parts, title="Test Tune"):
    """beats: [(time, value)], chords: [(time, harte)], parts: {participant: [note, ...]}."""
    (root / "Backing" / "01").mkdir(parents=True)
    jams = {"file_metadata": {"title": title}, "annotations": [
        {"namespace": "beat", "data": [{"time": t, "duration": 1.0, "value": v} for t, v in beats]},
        {"namespace": "chord", "data": [{"time": t, "duration": 1.0, "value": c} for t, c in chords]},
    ]}
    (root / "Backing" / "01" / "annotations.jams").write_text(json.dumps(jams))
    for p, notes in parts.items():
        d = root / f"Participant {p}" / "01"
        d.mkdir(parents=True)
        (d / "annotations.json").write_text(json.dumps({"notes": notes}))


def test_harte_symbols_parse_to_the_right_chords():
    cases = {"Bb:min7": (10, "m7"), "F:maj7": (5, "maj7"), "A:hdim7": (9, "m7b5"),
             "C:dim7": (0, "dim7"), "C#:7(b9)": (1, "7alt"), "Eb:maj6": (3, "6"),
             "D:min6": (2, "m6"), "G:sus4(b7)": (7, "sus"), "C:maj7/3": (0, "maj7"),
             "Db:9": (1, "7")}
    for harte, chord in cases.items():
        assert parse(harte_to_symbol(harte)) == chord, harte
    assert harte_to_symbol("N") == "NC"


def test_load_solos_places_notes_and_chords_on_the_beat_grid(tmp_path):
    # bar 1 at 0s, bar 2 at 2s with a mid-bar change on beat 3 (3s), bar 3 at 4s
    beats = [(0.0, 1), (2.0, 1), (3.0, 3), (4.0, 1)]
    chords = [(2.0, "D:min7"), (3.0, "G:7"), (4.0, "C:maj7")]
    notes = [note(2, 0, 62), note(2, 36, 65, dur=6), note(2, 48, 67, grace=1),
             note(3, 0, 64, dur=96, bar_type=0)]
    write_filosax(tmp_path, beats, chords, {1: notes, 2: [note(3, 12, 60)]})

    solos = load_solos(tmp_path, verbose=False)
    assert [s["solo_id"] for s in solos] == ["filosax_01_p1", "filosax_01_p2"]
    s = solos[0]
    assert s["notes"] == [{"pitch": 62, "onset": 4.0, "dur": 0.5},
                          {"pitch": 65, "onset": 5.5, "dur": 0.25},  # grace note dropped
                          {"pitch": 64, "onset": 8.0, "dur": 4.0}]
    assert s["chords"] == ["NC"] * 4 + ["D-7", "D-7", "G7", "G7"] + ["Cj7"] * 4
    assert s["meta"]["title"] == "Test Tune" and s["meta"]["source"] == "filosax"

    heads_out = load_solos(tmp_path, bar_types=(2,), verbose=False)[0]
    assert [n["pitch"] for n in heads_out["notes"]] == [62, 65]


def test_load_solos_drops_parts_off_the_4_4_grid(tmp_path):
    write_filosax(tmp_path, [(0.0, 1), (2.0, 1)], [(0.0, "C:maj7")], {1: [note(1, 100, 60)]})
    assert load_solos(tmp_path, verbose=False) == []


def test_missing_folder_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_solos(tmp_path / "nope", verbose=False)


def test_split_by_tune_keeps_every_take_of_a_tune_together(tmp_path):
    ids = [f"filosax_{t:02d}_p{p}" for t in range(20) for p in range(1, 6)]
    group_of = {s: s.split("_")[1] for s in ids}
    splits = split_by_solo(ids, seed=0, out_dir=tmp_path, group_of=group_of)
    tunes = {name: {group_of[s] for s in ss} for name, ss in splits.items()}
    assert not (tunes["train"] & tunes["val"]) and not (tunes["train"] & tunes["test"])
    assert sum(len(ss) for ss in splits.values()) == len(ids)
    assert len(tunes["train"]) == 16


def test_init_from_copies_decoder_and_chord_encoder(tmp_path):
    torch.manual_seed(0)
    pre = SoloModel(SMALL, "chords")
    torch.save({"model": pre.state_dict()}, tmp_path / "best.pt")

    torch.manual_seed(1)
    fresh = SoloModel(SMALL, "chords")
    assert init_from(fresh, tmp_path / "best.pt", "cpu") == []
    for k, v in pre.state_dict().items():
        assert torch.equal(v, fresh.state_dict()[k]), k

    other = SoloModel({**SMALL, "d_model": 16}, "chords")
    with pytest.raises(ValueError, match="different model config"):
        init_from(other, tmp_path / "best.pt", "cpu")
