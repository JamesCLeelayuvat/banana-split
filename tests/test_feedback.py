"""Human-feedback loop: storage, pair building, pair picking, the rating server, DPO training."""
import json
import queue
import threading
import types
import urllib.request

import pytest
import torch

from src import feedback as FB
from src.model.solo_model import SoloModel
from src.tokens import remi

TINY = {"d_model": 32, "chord_encoder": {"layers": 1, "heads": 2},
        "decoder": {"layers": 1, "heads": 2, "ff_dim": 64}, "max_len": 256, "dropout": 0.0,
        "text_encoder": {"name": "unused"}}
CHORDS = ["Dm7"] * 4 + ["G7"] * 4 + ["Cmaj7"] * 8


def tokens(pitches):
    phrase = {"bars": 4, "chords": CHORDS,
              "notes": [{"pitch": p, "onset": 12 * i, "dur": 6} for i, p in enumerate(pitches)]}
    return remi.encode(phrase)


def pref(choice, a=(60, 62, 64, 65), b=(70, 69, 67, 65), starred=None):
    row = {"chords": CHORDS, "caption": "", "a": tokens(a), "b": tokens(b), "choice": choice}
    if starred is not None:  # rows rated before stars existed have no "starred" field
        row["starred"] = starred
    return row


def test_prefs_roundtrip_and_pairs(tmp_path):
    path = tmp_path / "prefs.jsonl"
    for c in ("A", "B", "skip"):
        FB.append_pref(pref(c), path)
    rows = FB.load_prefs(path)
    assert [r["choice"] for r in rows] == ["A", "B", "skip"]
    pairs = FB.to_pairs(rows)
    assert len(pairs) == 2                                   # the skip is dropped
    assert pairs[0][0]["ids"] == rows[0]["a"]                # A chosen
    assert pairs[1][0]["ids"] == rows[1]["b"]                # B chosen
    assert FB.load_prefs(tmp_path / "missing.jsonl") == []


def test_pick_two_needs_finished_distinct_samples():
    eos = remi.vocab()[remi.EOS]
    good = {"tokens": tokens([60, 62, 64, 65]), "notes": [{}] * 4}
    other = {"tokens": tokens([60, 61, 62, 63]), "notes": [{}] * 4}
    short = {"tokens": tokens([60]), "notes": [{}]}
    unfinished = {"tokens": tokens([60, 62, 64, 65])[:-1], "notes": [{}] * 4}
    assert good["tokens"][-1] == eos
    assert FB.pick_two([good, short, unfinished, other]) == (good, other)
    assert FB.pick_two([good, dict(good)]) is None           # identical samples
    assert FB.pick_two([good, short]) is None


def test_split_pairs_holds_out_a_share():
    train, held = FB.split_pairs(list(range(20)), 0.15, seed=0)
    assert len(held) == 3 and len(train) == 17 and set(train) | set(held) == set(range(20))
    assert FB.split_pairs(list(range(6)), 0.05, 0)[1] != []  # at least one when >= 5
    assert FB.split_pairs(list(range(10)), 0.0, 0)[1] == []


def test_dpo_training_learns_a_consistent_preference():
    """Always preferring the rising line: after a few epochs the model agrees on held-out pairs."""
    torch.manual_seed(0)
    model = SoloModel(TINY, "chords")
    rising = [(60 + s, 62 + s, 64 + s, 65 + s) for s in range(0, 12, 2)]
    falling = [(70 - s, 69 - s, 67 - s, 65 - s) for s in range(0, 12, 2)]
    # the rising line is always the one picked, whether it's shown as A or as B
    prefs = [pref("A", a=r, b=f) if i % 2 else pref("B", a=f, b=r)
             for i, (r, f) in enumerate(zip(rising * 3, falling * 3))]
    pairs = FB.to_pairs(prefs)
    train, held = FB.split_pairs(pairs, 0.2, 0)
    args = types.SimpleNamespace(lr=3e-3, epochs=5, batch_size=4, beta=0.1, seed=0)
    state, history = FB.train_dpo(model, train, held, args, "cpu")
    assert history[-1]["train"]["agreement"] == 1.0
    assert history[-1]["train"]["loss"] < history[0]["train"]["loss"] or \
        history[0]["train"]["loss"] < 0.69
    assert set(state) == set(model.state_dict())


def test_rating_server_serves_pairs_and_records_choices(tmp_path, monkeypatch):
    monkeypatch.setattr(FB, "webbrowser", types.SimpleNamespace(open=lambda url: None))
    ready = queue.Queue()
    item = {"id": "p1", "phrase_id": "x", "chords": CHORDS, "caption": "a dense line",
            "tempo": 160.0, "a": tokens([60, 62, 64, 65]), "b": tokens([65, 64, 62, 60])}
    ready.put(item)
    maker = types.SimpleNamespace(error=None, is_alive=lambda: True)
    prefs = tmp_path / "prefs.jsonl"
    port = 18765
    t = threading.Thread(target=FB.serve, args=(ready, maker, "ckpt.pt", port, prefs), daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    for _ in range(50):
        try:
            page = urllib.request.urlopen(base + "/").read().decode()
            break
        except OSError:
            threading.Event().wait(0.1)
    assert "Which solo do you like better?" in page
    nxt = json.loads(urllib.request.urlopen(base + "/next").read())
    assert nxt["id"] == "p1" and nxt["rated"] == 0 and "Dm7" in nxt["chords"]
    req = urllib.request.Request(base + "/choice", data=json.dumps(
        {"id": "p1", "choice": "B", "starred": ["B"]}).encode(),
        headers={"Content-Type": "application/json"})
    reply = json.loads(urllib.request.urlopen(req).read())
    assert reply["rated"] == 1 and reply["starred"] == 1
    row = FB.load_prefs(prefs)[0]
    assert row["choice"] == "B" and row["a"] == item["a"] and row["ckpt"] == "ckpt.pt"
    assert row["starred"] == ["B"] and row["real"] is None
    assert reply["real"] is None and reply["real_seen"] == 0
    with pytest.raises(urllib.error.HTTPError):               # the same pair can't be rated twice
        urllib.request.urlopen(urllib.request.Request(base + "/choice", data=json.dumps(
            {"id": "p1", "choice": "A"}).encode()))


def test_stars_weight_pairs_and_become_examples():
    old = pref("A")                                          # rated before stars existed
    starred_win = pref("B", starred=["B"])
    starred_loser = pref("A", starred=["B"])                 # liked B, still chose A
    skip_star = pref("skip", starred=["A"])
    nothing = pref("skip")
    rows = [old, starred_win, starred_loser, skip_star, nothing]
    assert FB.usable_rows(rows) == rows[:4]
    weights = [w for _, _, w in FB.to_pairs(rows, star_weight=2.0)]
    assert weights == [1.0, 2.0, 1.0]                        # only a starred *winner* counts double
    items = FB.starred_items(rows)
    assert [it["ids"] for it in items] == [starred_win["b"], starred_loser["b"], skip_star["a"]]


def test_imitation_term_makes_starred_solos_more_likely():
    torch.manual_seed(0)
    model = SoloModel(TINY, "chords")
    rows = [pref("A", a=(60 + s, 64 + s, 67 + s, 72 + s), b=(61 + s, 66 + s, 58 + s, 70 + s),
                 starred=["A"]) for s in range(0, 8, 2)]
    pairs, starred = FB.to_pairs(rows, 2.0), FB.starred_items(rows)
    before = FB.imitation_nll(model, starred, "cpu")
    args = types.SimpleNamespace(lr=3e-3, epochs=3, batch_size=2, beta=0.1, seed=0, sft_weight=1.0)
    state, history = FB.train_dpo(model, pairs, [], args, "cpu", starred=starred)
    assert history[-1]["starred_nll"] < before
    # stars alone (all skips) still train
    model2 = SoloModel(TINY, "chords")
    only_stars = FB.starred_items([pref("skip", starred=["A"])])
    before2 = FB.imitation_nll(model2, only_stars, "cpu")
    _, hist2 = FB.train_dpo(model2, [], [], args, "cpu", starred=only_stars)
    assert hist2[-1]["starred_nll"] < before2


def test_real_clip_and_summary():
    prompt = {"real_notes": [{"pitch": 60 + i, "onset": 12 * i, "dur": 6} for i in range(6)],
              "bars": 4, "chords": CHORDS}
    clip = FB.real_clip(prompt, max_len=256)
    assert clip["tokens"] == remi.encode({"notes": prompt["real_notes"], "bars": 4,
                                         "chords": CHORDS})
    assert FB.real_clip(prompt, max_len=5) is None                       # too long to score
    assert FB.real_clip({**prompt, "real_notes": prompt["real_notes"][:2]}, 256) is None
    rows = [pref("A"), pref("B"), pref("B"), pref("skip"),
            {**pref("A", starred=["B"]), "real": "B"},                   # picked the model
            {**pref("B"), "real": "B"}]                                  # picked the real one
    st = FB.summarize(rows)
    assert (st["choices"], st["skips"], st["side_a"], st["side_n"]) == (5, 1, 1, 3)
    assert (st["real_fooled"], st["real_n"], st["real_stars"]) == (1, 2, 1)
    assert 0 <= st["side_p"] <= 1 and 0 <= st["real_p"] <= 1


def test_real_clips_come_once_per_block():
    maker = FB.PairMaker.__new__(FB.PairMaker)              # no thread, no model
    maker.args, maker.deck = types.SimpleNamespace(real_rate=0.2), []
    import random
    rng = random.Random(0)
    draws = [maker.next_is_real(rng) for _ in range(50)]
    assert all(sum(draws[i:i + 5]) == 1 for i in range(0, 50, 5))
    assert len({draws[i:i + 5].index(True) for i in range(0, 50, 5)}) > 1   # position varies
    maker.args.real_rate, maker.deck = 0.0, []
    assert not any(maker.next_is_real(rng) for _ in range(10))


def test_flat_metrics_names_and_nan():
    row = {"epoch": 2, "train": {"loss": 0.5, "agreement": 1.0},
           "held": {"loss": float("nan")}, "starred_nll": 1.4, "weimar_val_loss": 1.7}
    m = FB.flat_metrics(row)
    assert m == {"feedback/train_loss": 0.5, "feedback/train_agreement": 1.0,
                 "feedback/starred_nll": 1.4, "eval/weimar_val_loss": 1.7, "epoch": 2}


def test_choose_settings_varies_one_knob():
    import random
    maker = FB.PairMaker.__new__(FB.PairMaker)
    maker.args = types.SimpleNamespace(vary=True, guidance=2.0, temperature=0.9,
                                       guidance_grid=[1.0, 2.0, 3.0], temperature_grid=[0.8, 1.0])
    rng, seen = random.Random(0), set()
    for _ in range(40):
        a, b, knob = maker.choose_settings(rng)
        other = "temperature" if knob == "guidance" else "guidance"
        assert a[knob] != b[knob] and a[other] == b[other]
        assert a[knob] in getattr(maker.args, f"{knob}_grid")
        seen.add(knob)
    assert seen == {"guidance", "temperature"}
    maker.args.vary = False
    a, b, knob = maker.choose_settings(rng)
    assert knob is None and a == b == {"guidance": 2.0, "temperature": 0.9, "phrasing": 0.0}


def test_choose_settings_can_vary_phrasing_alone():
    import random
    maker = FB.PairMaker.__new__(FB.PairMaker)
    # one-value grids are never varied: this setup tests phrasing only
    maker.args = types.SimpleNamespace(vary=True, guidance=2.0, temperature=0.9, phrasing=0.0,
                                       guidance_grid=[2.0], temperature_grid=[0.9],
                                       phrasing_grid=[0.0, 1.0, 2.0])
    rng = random.Random(0)
    for _ in range(20):
        a, b, knob = maker.choose_settings(rng)
        assert knob == "phrasing" and a["phrasing"] != b["phrasing"]
        assert a["guidance"] == b["guidance"] == 2.0 and a["temperature"] == b["temperature"]


def test_settings_table_ranks_the_preferred_value():
    def row(win_g, lose_g, choice="A"):
        g = {"A": win_g, "B": lose_g} if choice == "A" else {"A": lose_g, "B": win_g}
        return {"choice": choice, "varied": "guidance",
                "settings": {s: {"guidance": g[s], "temperature": 0.9} for s in "AB"}}
    prefs = ([row(1.5, 2.5)] * 6 + [row(1.5, 3.0, "B")] * 5 + [row(2.5, 3.0)] * 4
             + [row(2.5, 1.5)] * 1 + [{"choice": "skip", "varied": "guidance"}])
    table = FB.settings_table(prefs)
    g = table["guidance"]
    assert g[1.5]["wins"] == 11 and g[1.5]["n"] == 12
    assert g[1.5]["strength"] > g[2.5]["strength"] > g[3.0]["strength"]
    assert "temperature" not in table
    st = FB.bradley_terry([("x", "y")] * 3)
    assert st["x"] > 1 > st["y"]


def test_resolve_ckpt_latest_picks_newest_feedback_run(tmp_path):
    import os

    import pytest

    from src.feedback import resolve_ckpt

    assert resolve_ckpt("best.pt", tmp_path) == "best.pt"
    with pytest.raises(SystemExit):
        resolve_ckpt("latest", tmp_path)
    for i, name in enumerate(["feedback-1209-0320", "feedback-1209-0247"]):
        f = tmp_path / "outputs" / "checkpoints" / name / "best.pt"
        f.parent.mkdir(parents=True)
        f.write_bytes(b"")
        os.utime(f, (1000 + i, 1000 + i))   # the second folder is written last
    assert resolve_ckpt("latest", tmp_path) == "outputs/checkpoints/feedback-1209-0247/best.pt"
