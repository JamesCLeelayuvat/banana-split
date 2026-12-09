"""Blind listening test: balanced sides, the binomial test, and scoring answers against the key."""
import random

from src.eval.blind_test import balanced_sides, binom_p, chords_text, page, tally


def test_sides_are_balanced_and_shuffled():
    sides = balanced_sides(20, random.Random(0))
    assert sides.count("A") == sides.count("B") == 10
    assert sides != ["A"] * 10 + ["B"] * 10
    assert sorted(balanced_sides(5, random.Random(1))) == ["A", "A", "B", "B", "B"]


def test_binomial_p_value():
    assert binom_p(10, 20) == 1.0
    assert abs(binom_p(15, 20) - 0.04139) < 1e-4      # known value
    assert binom_p(15, 20) == binom_p(5, 20)
    assert binom_p(0, 0) == 1.0


def test_chords_text_groups_beats_into_bars():
    assert chords_text(["Dm7", "Dm7", "G7", "G7", "Cj7", "Cj7", "Cj7", "Cj7"]) == "Dm7 G7 | Cmaj7"
    assert chords_text(["F-7", "F-7", "Bb7", "Bb7", "Eo", "Eo", "Eo7", "Eo7"]) == "Fm7 Bb7 | Edim Edim7"


def test_tally_maps_letters_to_models():
    key = [{"pair": "01", "dpo_side": "A", "asked": {"register": "low"}, "reward_before": 0.5, "reward_after": 1.0},
           {"pair": "02", "dpo_side": "B", "asked": {"density": "sparse"}, "reward_before": 1.0, "reward_after": 0.5}]
    answers = [{"listener": "x", "pair": "01", "match": "A", "musical": "same"},   # DPO
               {"listener": "x", "pair": "02", "match": "A", "musical": "B"},      # original, DPO
               {"listener": "y", "pair": "1", "match": "B", "musical": "A"}]       # original, DPO
    r = tally(key, answers)
    assert (r["match"]["dpo"], r["match"]["original"], r["match"]["same"]) == (1, 2, 0)
    assert (r["musical"]["dpo"], r["musical"]["original"], r["musical"]["same"]) == (2, 0, 1)
    assert r["match"]["by_feature"]["register"] == {"dpo": 1, "original": 1, "same": 0}
    assert r["match"]["by_listener"]["x"] == {"dpo": 1, "original": 1, "same": 0}
    # x on pair 01 picked DPO (reward agrees), x on 02 picked original (agrees), y on 01 disagrees
    assert abs(r["match"]["agree_with_reward"] - 2 / 3) < 1e-9
    assert r["reward"]["dpo_higher"] == 1 and r["reward"]["original_higher"] == 1


def test_page_embeds_pairs_and_escapes_captions():
    html = page([{"pair": "01", "caption": 'low <b> "line"', "chords": "C", "A": "clips/a.wav",
                  "B": "clips/b.wav"}], "t1")
    assert "clips/a.wav" in html and '"blindtest:t1"' in html and "esc(p.caption)" in html
