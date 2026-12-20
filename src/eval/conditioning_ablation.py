"""Conditioning ablation: does a trained model's prediction depend on its captions and chords?

For every Weimar validation phrase, teacher-forced cross-entropy (no label smoothing, as in
train.evaluate) is measured with the real inputs and with one input replaced:

    shuffled captions   each phrase gets another phrase's caption (several seeds)
    empty captions      every caption is "" (the learned null text vector)
    instrument swapped  only the instrument words in the caption change, to one of the opposite
                        register (tenor -> trumpet, trumpet -> baritone sax, ...); scored on the
                        phrases whose caption names an instrument
    shuffled chords     each phrase gets another phrase's chord progression of the same length
    chords +1 semitone  every chord moved up a half step

A loss increase over 'real' means the model relies on that input. Changes are per-token
(nats), overall and per token type. 95% intervals come from a cluster bootstrap that resamples
whole solos, because phrases of one solo overlap and are not independent.

Usage: python -m src.eval.conditioning_ablation CKPT [CKPT ...] [--out results.json]
With two checkpoints, the second is also compared to the first (change in each effect).
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from src.data.augment import _transpose_symbol
from src.data.dataset import collate, encode_item, load_captions
from src.data.phrases import load_phrases
from src.generate import load_model
from src.tokens import remi
from src.train import ROOT, lm_loss

KINDS = ["Bar", "Position", "Pitch", "Duration", "other"]
SEEDS = (0, 1, 2)
N_BOOT = 2000
BATCH = 64

# instrument words in captions -> a replacement from the opposite end of the register
_LOW = "baritone sax"
_HIGH = "trumpet"
INSTRUMENT_SWAP = [
    (r"\b(baritone|bari)( sax(ophone)?)?\b", _HIGH),
    (r"\bbass clarinet\b", _HIGH),
    (r"\btenor( sax(ophone)?)?\b", _HIGH),
    (r"\btrombone\b", _HIGH),
    (r"\b(piano|guitar)\b", _HIGH),
    (r"\b(trumpet|cornet)(er)?\b", _LOW),
    (r"\bsoprano( sax(ophone)?)?\b", _LOW),
    (r"\balto( sax(ophone)?)?\b", _LOW),
    (r"\bclarinet\b", _LOW),
    (r"\b(vibraphone|vibes)\b", _LOW),
]


def swap_instrument(caption: str) -> str | None:
    """Caption with its instrument words replaced, or None if it names no instrument."""
    for pattern, repl in INSTRUMENT_SWAP:
        new, n = re.subn(pattern, repl, caption, flags=re.IGNORECASE)
        if n:
            return new
    return None


def token_kinds() -> torch.Tensor:
    inv = {v: k for k, v in remi.vocab().items()}
    names = [inv[i].split("_")[0] for i in range(len(inv))]
    return torch.tensor([KINDS.index(n) if n in KINDS[:4] else 4 for n in names])


@torch.no_grad()
def phrase_losses(model, items: list[tuple[dict, str]], kind: torch.Tensor):
    """Per-phrase summed loss and token count per token type: two arrays [n, 5]."""
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=remi.pad_id(), reduction="none")
    sums, counts = np.zeros((len(items), 5)), np.zeros((len(items), 5))
    for b in range(0, len(items), BATCH):
        batch = collate([encode_item(p, c) for p, c in items[b:b + BATCH]])
        tgt = batch["ids"][:, 1:]
        loss = lm_loss(model, batch, loss_fn).view(tgt.shape)
        keep = tgt.ne(remi.pad_id())
        k = kind[tgt]
        for t in range(5):
            m = keep & k.eq(t)
            sums[b:b + len(tgt), t] = (loss * m).sum(1).numpy()
            counts[b:b + len(tgt), t] = m.sum(1).numpy()
    return sums, counts


def variants(phrases: list[dict], captions: list[str]) -> dict[str, list]:
    """name -> list of (items, phrase_indices) runs; several runs = several shuffle seeds."""
    n = len(phrases)
    out = {"real": [([(p, c) for p, c in zip(phrases, captions)], list(range(n)))]}
    out["shuffled captions"], out["shuffled chords"] = [], []
    by_len = defaultdict(list)
    for i, p in enumerate(phrases):
        by_len[len(p["chords"])].append(i)
    for seed in SEEDS:
        rng = random.Random(seed)
        perm = list(range(n))
        rng.shuffle(perm)
        out["shuffled captions"].append(([(p, captions[perm[i]]) for i, p in enumerate(phrases)],
                                         list(range(n))))
        cperm = list(range(n))
        for idx in by_len.values():
            sh = idx[:]
            rng.shuffle(sh)
            for a, b in zip(idx, sh):
                cperm[a] = b
        out["shuffled chords"].append(
            ([({**p, "chords": phrases[cperm[i]]["chords"]}, captions[i]) for i, p in enumerate(phrases)],
             list(range(n))))
    out["empty captions"] = [([(p, "") for p in phrases], list(range(n)))]
    swapped = [(i, swap_instrument(c)) for i, c in enumerate(captions)]
    swapped = [(i, c) for i, c in swapped if c is not None]
    out["instrument swapped"] = [([(phrases[i], c) for i, c in swapped], [i for i, _ in swapped])]
    out["chords +1 semitone"] = [
        ([({**p, "chords": [_transpose_symbol(c, 1) for c in p["chords"]]}, captions[i])
          for i, p in enumerate(phrases)], list(range(n)))]
    return out


def run_model(ckpt: str, phrases, captions, kind) -> dict:
    """name -> (sums [n, 5], counts [n, 5], mask [n]) averaged over seeds; mask = phrases scored."""
    model = load_model(ckpt, "cpu")
    model.eval()
    res = {}
    for name, runs in variants(phrases, captions).items():
        S, C = np.zeros((len(phrases), 5)), np.zeros((len(phrases), 5))
        mask = np.zeros(len(phrases), bool)
        for items, idx in runs:
            s, c = phrase_losses(model, items, kind)
            S[idx] += s / len(runs)
            C[idx] += c / len(runs)
            mask[idx] = True
        res[name] = (S, C, mask)
        print(f"  {name:20s} {S.sum() / C.sum():.4f}", flush=True)
    return res


def mean_loss(S, C, rows, cols=slice(None)) -> float:
    return S[rows][:, cols].sum() / C[rows][:, cols].sum()


def effect(res, name, rows, cols=slice(None)) -> float:
    """Loss change vs real on the same phrases."""
    S, C, _ = res[name]
    R, RC, _ = res["real"]
    return mean_loss(S, C, rows, cols) - mean_loss(R, RC, rows, cols)


def bootstrap(fn, clusters: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    ids = np.unique(clusters)
    groups = {c: np.flatnonzero(clusters == c) for c in ids}
    vals = []
    for _ in range(N_BOOT):
        pick = rng.choice(ids, len(ids), replace=True)
        vals.append(fn(np.concatenate([groups[c] for c in pick])))
    return tuple(np.percentile(vals, [2.5, 97.5]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--out", default="outputs/ablation/conditioning_ablation.json")
    args = ap.parse_args()

    model0 = load_model(args.ckpts[0], "cpu")
    max_len = model0.decoder.max_len + 1
    del model0
    caps = load_captions(ROOT / "data" / "captions" / "captions.jsonl")
    phrases = [p for p in load_phrases("val", "weimar") if len(remi.encode(p)) <= max_len]
    captions = [caps[p["phrase_id"]][0] for p in phrases]  # first caption, as in train.evaluate
    clusters = np.array([p["phrase_id"].rsplit("_", 1)[0] for p in phrases])
    kind = token_kinds()
    print(f"{len(phrases)} val phrases from {len(np.unique(clusters))} solos; "
          f"{sum(swap_instrument(c) is not None for c in captions)} captions name an instrument")

    results, all_res = {}, []
    names = ["shuffled captions", "empty captions", "instrument swapped", "shuffled chords",
             "chords +1 semitone"]
    for ckpt in args.ckpts:
        print(f"\n{ckpt}")
        res = run_model(ckpt, phrases, captions, kind)
        all_res.append(res)
        rng = np.random.default_rng(0)
        out = {"real_loss": mean_loss(*res["real"][:2], np.arange(len(phrases)))}
        for name in names:
            rows = np.flatnonzero(res[name][2])
            cl = clusters[rows]
            d = effect(res, name, rows)
            lo, hi = bootstrap(lambda r: effect(res, name, rows[r]), cl, rng)
            per = {KINDS[t]: effect(res, name, rows, [t]) for t in range(4)}
            out[name] = {"delta": d, "ci95": [lo, hi], "n_phrases": len(rows), "by_type": per}
        results[ckpt] = out

    if len(all_res) == 2:
        a, b = all_res
        rng = np.random.default_rng(1)
        diff = {}
        for name in names:
            rows = np.flatnonzero(a[name][2])
            f = lambda r: effect(b, name, rows[r]) - effect(a, name, rows[r])
            d = f(np.arange(len(rows)))
            lo, hi = bootstrap(f, clusters[rows], rng)
            diff[name] = {"delta_change": d, "ci95": [lo, hi]}
        rows = np.arange(len(phrases))
        f = lambda r: mean_loss(*b["real"][:2], r) - mean_loss(*a["real"][:2], r)
        diff["real loss"] = {"delta_change": f(rows), "ci95": list(bootstrap(f, clusters, rng))}
        results["second_minus_first"] = diff

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))

    for ckpt in args.ckpts:
        r = results[ckpt]
        print(f"\n== {ckpt}   real loss {r['real_loss']:.4f}")
        print(f"{'variant':20s} {'delta':>8s}  {'95% CI':>18s}   " + " ".join(f"{k:>8s}" for k in KINDS[:4]))
        for name in names:
            e = r[name]
            print(f"{name:20s} {e['delta']:+8.4f}  [{e['ci95'][0]:+.4f}, {e['ci95'][1]:+.4f}]   "
                  + " ".join(f"{e['by_type'][k]:+8.4f}" for k in KINDS[:4])
                  + (f"   (n={e['n_phrases']})" if e["n_phrases"] != len(phrases) else ""))
    if "second_minus_first" in results:
        print(f"\n== change, second minus first")
        for name, e in results["second_minus_first"].items():
            print(f"{name:20s} {e['delta_change']:+8.4f}  [{e['ci95'][0]:+.4f}, {e['ci95'][1]:+.4f}]")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
