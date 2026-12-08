"""DPO pieces: caption mentions, the feature reward, seq_logprob and the DPO loss/update."""
import copy
import math

import torch

from src.data.dataset import encode_item, make_batch
from src.dpo import dpo_loss, mentioned, pair_logprobs, reward, seq_logprob
from src.model.solo_model import SoloModel
from src.tokens import remi
from src.train import lm_loss

SMALL = {"d_model": 32, "chord_encoder": {"layers": 1, "heads": 2},
         "decoder": {"layers": 1, "heads": 2, "ff_dim": 64}, "max_len": 64,
         "text_encoder": {"name": "unused"}}
BINS = {"mean_pitch": [60, 70], "density": [1.0, 2.0], "range": [10, 15], "mean_interval": [2, 3],
        "rest_fraction": [0.3, 0.4], "slope": [-1, 1], "sixteenth_share": [0.1, 0.2],
        "triplet_share": [0.0, 0.1], "chromatic_rate": [0.0, 0.05], "outside_rate": [0.05, 0.15]}


def phrase(pitches, step=12, chords=None):
    notes = [{"pitch": p, "onset": i * step, "dur": step} for i, p in enumerate(pitches)]
    return {"notes": notes, "bars": 1, "chords": chords or ["Cj7"] * 4}


def test_mentioned_finds_the_features_a_caption_talks_about():
    cap = "A sparse, descending line down low with lots of triplets, staying inside"
    assert mentioned(cap) == ["register", "density", "contour", "rhythm", "harmony"]
    assert mentioned("a smooth bebop phrase") == []
    assert mentioned("dense sixteenth runs", ("density",)) == ["density"]


def test_reward_counts_asked_for_words_and_chord_tones():
    high = phrase([76, 79, 84, 79])            # high register, C-major chord tones on the beats
    r = reward(high, {"register": "high"}, BINS, chord_tone_weight=0.5)
    assert r["match"] == 1.0 and r["chord_tone_rate"] == 1.0 and r["reward"] == 1.5
    low = reward(phrase([50, 51, 53, 54]), {"register": "high"}, BINS, chord_tone_weight=0.5)
    assert low["match"] == 0.0 and low["reward"] < r["reward"]
    assert reward(phrase([60, 62]), {"register": "high"}, BINS)["reward"] == 0.0  # too short


def test_seq_logprob_is_the_summed_negative_cross_entropy():
    torch.manual_seed(0)
    model = SoloModel(SMALL, "chords").eval()
    batch = make_batch([phrase([60, 64, 67, 72]), phrase([62, 65, 69])])
    lp = seq_logprob(model, batch)
    ce = lm_loss(model, batch, torch.nn.CrossEntropyLoss(ignore_index=remi.pad_id(), reduction="sum"))
    assert lp.shape == (2,) and (lp < 0).all()
    assert torch.allclose(-lp.sum(), ce, atol=1e-4)


def test_dpo_loss_starts_at_log2_and_a_step_widens_the_margin():
    torch.manual_seed(0)
    model = SoloModel(SMALL, "chords").eval()
    ref = copy.deepcopy(model).requires_grad_(False)
    chosen = [encode_item(phrase([60, 64, 67, 72]))]
    rejected = [encode_item(phrase([61, 66, 70, 75]))]

    pi_w, pi_l = pair_logprobs(model, chosen, rejected, "cpu")
    with torch.no_grad():
        ref_w, ref_l = pair_logprobs(ref, chosen, rejected, "cpu")
    loss, margin = dpo_loss(pi_w, pi_l, ref_w, ref_l, beta=0.1)
    assert abs(loss.item() - math.log(2)) < 1e-5 and abs(margin.item()) < 1e-5

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(5):
        pi_w, pi_l = pair_logprobs(model, chosen, rejected, "cpu")
        loss, margin = dpo_loss(pi_w, pi_l, ref_w, ref_l, beta=0.1)
        opt.zero_grad()
        loss.backward()
        opt.step()
    pi_w, pi_l = pair_logprobs(model, chosen, rejected, "cpu")
    new_loss, new_margin = dpo_loss(pi_w, pi_l, ref_w, ref_l, beta=0.1)
    assert new_margin.item() > 0 and new_loss.item() < math.log(2)
    assert (pi_w - ref_w).item() > (pi_l - ref_l).item()
