"""Live demo: progression parsing and the sliding-window continuation (no audio)."""
import pytest
import torch

from src import demo
from src.model.solo_model import SoloModel

TINY = {"d_model": 32, "chord_encoder": {"layers": 1, "heads": 2},
        "decoder": {"layers": 1, "heads": 2, "ff_dim": 64}, "max_len": 256, "dropout": 0.0,
        "text_encoder": {"name": "unused"}}


def test_presets_parse_and_bad_changes_raise():
    for changes in demo.PRESETS.values():
        assert len(demo.progression(changes)) % 4 == 0
    with pytest.raises(ValueError):
        demo.progression("Dm7 | Q7")
    with pytest.raises(ValueError):
        demo.progression("")


def test_sections_continue_the_line_and_walk_the_progression(monkeypatch):
    import src.generate as G
    torch.manual_seed(0)
    st = demo.Streamer(SoloModel(TINY, "chords"), None, seed=0, render=False)
    seen = []
    real = G.sample_batch

    def spy(model, jobs, **kw):
        seen.append((jobs[0][0], kw.get("prefix")))
        return real(model, jobs, **kw)
    monkeypatch.setattr(G, "sample_batch", spy)

    s = {"chords": "C7 | F7 | G7 | Am7 | Dm7 | G7", "text": "", "tempo": 120}
    a = st.next_section(s)
    first_notes = st.played[0]
    b = st.next_section(s)
    assert a["bars"].startswith("1-2") and b["bars"].startswith("3-4")
    assert a["seconds"] == pytest.approx(4.0)                 # 8 beats at 120 bpm
    win1, pre1 = seen[0]
    win2, pre2 = seen[1]
    assert pre1 is None and win1[:8] == ["C7"] * 4 + ["F7"] * 4
    assert pre2 == G.continuation_prefix(first_notes, 2)      # continues what was played
    assert win2 == ["C7"] * 4 + ["F7"] * 4 + ["G7"] * 4 + ["Am7"] * 4
    assert all(0 <= n["onset"] < 96 for n in st.played[0])
    st.next_section(s)
    assert st.next_section(s)["bars"].startswith("1-2")       # 6 bars loop: 1-2, 3-4, 5-6, 1-2
    s2 = {**s, "chords": "Bb7 | Eb7"}
    assert st.next_section(s2)["bars"].startswith("1-2")      # new changes start at the top
