"""Control test pieces that don't need a model: caption frames, effect sizes, the report."""
import math

from src.dpo import mentioned
from src.eval.control_test import CONTROLS, FEATURES, FRAME, MEASURES, cohens_d, summary_md


def test_each_control_caption_mentions_only_its_feature():
    for _, feature, measure, (_, phrase_a), (_, phrase_b) in CONTROLS:
        assert measure in MEASURES
        for phrase in (phrase_a, phrase_b):
            assert mentioned(FRAME.format(phrase)) == [feature], phrase
    assert mentioned(FRAME.format("")) == []          # the frame itself names no feature


def test_cohens_d_sign_and_size():
    a, b = [1.0, 2.0, 3.0], [3.0, 4.0, 5.0]
    assert math.isclose(cohens_d(a, b), 2.0)          # means differ by 2, pooled SD 1
    assert math.isclose(cohens_d(b, a), -2.0)
    assert math.isnan(cohens_d([1.0], b))


def test_summary_renders_all_three_questions():
    row = {"guidance": 0, "caption_match": 0.3, **{f"match_{f}": 0.3 for f in FEATURES},
           "chord_tone_rate": 0.5, "notes_per_phrase": 30, "pitch_class_entropy": 3.5,
           "unusable_rate": 0.0, "dist_to_real": 0.9, "p_vs_baseline": None}
    ctl = {"label": "register: low -> high", "measure": "mean_pitch", "mean_a": 55, "mean_b": 74,
           "d": 10.0, "d_ci": [9.0, 11.0], "p_mannwhitney": 1e-4, "hit_b_given_a": 0.0,
           "hit_b_given_b": 1.0, "effects": {m: 0.1 for m in MEASURES}}
    res = {"checkpoint": "x.pt", "settings": {"temperature": 0.9, "top_p": 0.9},
           "sweep": {"n_prompts": 8, "samples_per_prompt": 2, "rows": [row, {**row, "guidance": 2, "p_vs_baseline": 0.01}],
                     "real": {"chord_tone_rate": 0.55, "notes_per_phrase": 22, "pitch_class_entropy": 3.4}},
           "control": {"frame": FRAME, "guidance": 2, "chord_progressions": 4, "samples_per_caption": 8, "rows": [ctl]}}
    md = summary_md(res)
    assert "## Q1" in md and "## Q2" in md and "## Q3" in md and "+10.00" in md and "1.0e-02" in md
