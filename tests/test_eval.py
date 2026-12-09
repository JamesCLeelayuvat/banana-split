"""Evaluation sets, diversity/copying, and the human-description test statistics."""
import numpy as np
import pytest
import torch

from src.eval import human_test as HT
from src.eval import diversity as D
from src.eval.eval_sets import generate_over, load_source, save_set, test_refs
from src.model.solo_model import SoloModel

TINY = {"d_model": 32, "chord_encoder": {"layers": 1, "heads": 2},
        "decoder": {"layers": 1, "heads": 2, "ff_dim": 64}, "max_len": 256, "dropout": 0.0,
        "text_encoder": {"name": "unused"}}
II_V_I = ["Dm7"] * 4 + ["G7"] * 4 + ["Cmaj7"] * 8
BLUES = ["F7"] * 8 + ["Bb7"] * 4 + ["F7"] * 4


def phrase(pitches, onsets=None, chords=("C7",) * 16, pid="p", solo="s", start=0):
    onsets = onsets if onsets is not None else [6 * i for i in range(len(pitches))]
    return {"phrase_id": pid, "solo_id": solo, "start_bar": start, "bars": 4,
            "chords": list(chords), "meta": {"tempo": 200},
            "notes": [{"pitch": p, "onset": o, "dur": 6} for p, o in zip(pitches, onsets)]}


# ---------------------------------------------------------------- generation over test chords

def test_generate_over_gives_each_row_its_text():
    torch.manual_seed(0)
    model = SoloModel(TINY, "chords")          # not 'full': texts are dropped, as in generation
    refs = [phrase([60], chords=II_V_I, pid="a"), phrase([60], chords=BLUES, pid="b")]
    gen = generate_over(model, refs, ["dense", "sparse"], tag="m")
    assert [g["text"] for g in gen] == ["", ""]
    with pytest.raises(ValueError):
        generate_over(model, refs, ["only one"])


def test_generate_over_pairs_samples_with_refs(tmp_path):
    torch.manual_seed(0)
    refs = [phrase([60], chords=II_V_I, pid="a"), phrase([60], chords=BLUES, pid="b")]
    gen = generate_over(SoloModel(TINY, "chords"), refs, tag="m", batch_size=1)
    assert [g["source_phrase"] for g in gen] == ["a", "b"]
    assert [g["chords"] for g in gen] == [II_V_I, BLUES]
    assert gen[0]["phrase_id"] == "a__m" and gen[0]["meta"]["tempo"] == 200
    path = save_set(gen, tmp_path / "set.json")
    assert "tokens" not in load_source(path)[0] and len(load_source(path)) == 2


def test_test_refs_is_fixed_and_skips_overlaps():
    pool = [phrase([60], pid=f"s{s}_b{b}", solo=f"s{s}", start=b)
            for s in range(3) for b in range(0, 12, 2)]
    a, b = test_refs(5, seed=1, phrases=pool), test_refs(5, seed=1, phrases=pool)
    assert [p["phrase_id"] for p in a] == [p["phrase_id"] for p in b]
    keys = [(p["solo_id"], p["start_bar"] // 4) for p in test_refs(None, phrases=pool)]
    assert len(keys) == len(set(keys)) == 9      # 3 solos x 3 four-bar windows


# ---------------------------------------------------------------- diversity

def test_entropy():
    assert D.entropy({"a": 5}) == 0
    assert D.entropy({i: 1 for i in range(8)}) == pytest.approx(3.0)
    one_note = [phrase([60] * 8)]
    chromatic = [phrase(list(range(60, 72)))]
    assert D.pitch_class_entropy(one_note) == 0
    assert D.pitch_class_entropy(chromatic) == pytest.approx(np.log2(12))
    assert D.rhythm_entropy(one_note) == pytest.approx(3.0)   # 8 different positions


def test_relative_entropy_follows_the_chord():
    # the root of each bar's chord every time: one degree, though 3 pitch classes
    p = phrase([62, 67, 60], onsets=[0, 48, 96], chords=II_V_I)
    assert D.pitch_class_entropy([p]) > 0
    assert D.relative_pitch_class_entropy([p]) == 0


def test_longest_copied_run_is_transposition_free():
    train = [phrase([60, 62, 64, 65, 67, 69, 71, 72, 74, 76])]
    index = D.TrainIndex(train, k=3)
    copy = phrase([65, 67, 69, 70, 72, 74, 76, 77, 50])        # 8 notes of it, up a 4th
    assert D.longest_copied_run(copy, index) == 8
    short = phrase([60, 62, 50, 51])                           # only the first step matches
    assert D.longest_copied_run(short, index) == 2
    assert D.longest_copied_run(phrase([70, 40]), index) == 1
    assert D.longest_copied_run(phrase([]), index) == 0
    other_rhythm = phrase([60, 62, 64, 65], onsets=[0, 4, 8, 12])
    assert D.longest_copied_run(other_rhythm, index) == 1


def test_diversity_evaluate():
    train = [phrase([60, 62, 64, 65, 67, 69, 71, 72, 74, 76])]
    r = D.evaluate([phrase([60, 62, 64, 65, 67, 69, 71, 72, 74])], D.TrainIndex(train))
    assert r["copied_max"] == 9 and r["copied_alert"] == 1.0


# ---------------------------------------------------------------- human-description test

def test_word_agreement():
    samples = [{"register": "high", "density": "dense"}, {"register": "low", "density": "dense"}]
    refs = [{"register": "high", "density": "sparse"}, {"register": "high", "density": None}]
    r = HT.word_agreement(samples, refs)
    assert r["register"] == 0.5 and r["density"] == 0.0 and r["contour"] is None
    assert r["mean"] == pytest.approx(0.25)


def test_words_of_handles_empty_phrases():
    bins = {k: [0.0, 1.0] for k in ("mean_pitch", "density", "range", "mean_interval",
                                    "rest_fraction", "slope", "sixteenth_share", "triplet_share",
                                    "chromatic_rate", "outside_rate")}
    words = HT.words_of([phrase([]), phrase([60, 64, 67])], bins)
    assert words[0] == {} and words[1]["register"] == "high"


def test_human_prepare_writes_empty_rows_and_loader_skips_them(tmp_path, monkeypatch):
    import json

    import pytest

    from src.eval import human_test as H

    refs = [{"phrase_id": f"t_{i}", "notes": [], "chords": []} for i in range(3)]
    monkeypatch.setattr(H, "test_refs", lambda n, seed=0: refs[:n])
    path = tmp_path / "d.jsonl"
    rows = H.prepare(3, ("A", "B"), path=path, clips=None)
    assert len(rows) == 6 and all(r["text"] == "" for r in rows)
    assert H.load_descriptions(path) == []          # nothing written yet

    lines = [json.loads(l) for l in path.read_text().splitlines()]
    lines[0]["text"] = "a sparse line down low"
    path.write_text("".join(json.dumps(r) + "\n" for r in lines))
    assert [d["text"] for d in H.load_descriptions(path)] == ["a sparse line down low"]
    with pytest.raises(SystemExit):                 # never overwrites written descriptions
        H.prepare(3, path=path, clips=None)
