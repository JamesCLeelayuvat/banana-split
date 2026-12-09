"""Human-description test: does the model follow descriptions we wrote ourselves?

control_test.py checks one-word swaps in a fixed caption frame. This checks free-form wording the
model never trained on: data/human_eval/descriptions.jsonl, rows {"phrase_id", "text", "author"},
each written while listening to one real test phrase.

For each description, generate k samples over that phrase's chords with the description and k
without any text (same seeds). For every feature word the real phrase has (register, density,
contour, rhythm, harmony, range, intervals, space; src.captions.features.to_words), count how
often the samples get the same word. The description is doing its job when the "with text"
agreement is clearly above "without". Reported overall and per author.

Usage:
    python -m src.eval.human_test --ckpt best.pt --k 4
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.captions import features as F
from src.eval.eval_sets import generate_over, load_source, ref_tempo, save_set, test_refs

ROOT = Path(__file__).resolve().parents[2]
DESCRIPTIONS = ROOT / "data" / "human_eval" / "descriptions.jsonl"
CLIPS = ROOT / "data" / "human_eval" / "clips"
# Playable features only (style / tempo / instrument are metadata).
WORD_KEYS = ("register", "density", "contour", "rhythm", "harmony", "range", "intervals", "space")


def get_bins() -> dict:
    """The caption cut-offs (data/features/bins.json); fitted from the train split if missing."""
    try:
        return F.load_bins()
    except FileNotFoundError:
        print("note: no data/features/bins.json, fitting the thirds from the train split "
              "(run python -m src.captions.features to save them)")
        return F.fit_bins([F.compute_features(p) for p in load_source("train")])


def words_of(phrases: list[dict], bins: dict) -> list[dict]:
    """Feature words per phrase ({} for an empty phrase)."""
    return [F.to_words(F.compute_features(p), bins) if p["notes"] else {} for p in phrases]


def load_descriptions(path: str | Path = DESCRIPTIONS) -> list[dict]:
    """The filled-in descriptions: rows whose text is still empty are skipped."""
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return [r for r in rows if r.get("text", "").strip()]


def prepare(n: int = 50, authors: tuple[str, ...] = ("A",), seed: int = 0,
            path: str | Path = DESCRIPTIONS, clips: str | Path | None = CLIPS,
            soundfont: str | None = None) -> list[dict]:
    """Pick n test phrases (no overlapping bars), write one empty row per phrase and author to
    `path`, and render each phrase to clips/<NN>_<phrase_id>.wav. Refuses to overwrite a file
    that already has any text written in it."""
    path = Path(path)
    if path.exists() and any(r.get("text", "").strip() for r in
                             (json.loads(l) for l in path.read_text().splitlines() if l.strip())):
        raise SystemExit(f"{path} already has descriptions written: not overwriting it")
    refs = test_refs(n, seed=seed)
    rows = [{"phrase_id": r["phrase_id"], "author": a, "text": ""} for a in authors for r in refs]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    if clips is not None and soundfont:
        from src.render import render_phrase
        for i, r in enumerate(refs, 1):
            render_phrase(r, str(clips), soundfont, tempo=ref_tempo(r),
                          name=f"{i:02d}_{r['phrase_id']}")
    return rows


def word_agreement(sample_words: list[dict], ref_words: list[dict]) -> dict:
    """Per word key: share of samples whose word equals their reference phrase's word (only
    where the reference has a word), plus their mean."""
    out = {}
    for key in WORD_KEYS:
        same = [w.get(key) == rw[key] for w, rw in zip(sample_words, ref_words)
                if rw.get(key) is not None]
        out[key] = float(np.mean(same)) if same else None
    scores = [v for v in out.values() if v is not None]
    out["mean"] = float(np.mean(scores)) if scores else None
    return out


def run(model, descriptions: list[dict], k: int = 4, bins: dict | None = None, seed: int = 0,
        out_dir: str | Path | None = None, **sample_kwargs) -> dict:
    bins = bins or get_bins()
    by_id = {p["phrase_id"]: p for p in load_source("test")}
    missing = [d["phrase_id"] for d in descriptions if d["phrase_id"] not in by_id]
    if missing:
        raise ValueError(f"descriptions for phrases not in the test split: {missing[:5]}")
    rows = [d for d in descriptions for _ in range(k)]
    refs = [by_id[d["phrase_id"]] for d in rows]
    ref_words = words_of(refs, bins)

    with_text = generate_over(model, refs, [d["text"] for d in rows], "human", seed=seed,
                              **sample_kwargs)
    without = generate_over(model, refs, "", "none", seed=seed, **sample_kwargs)
    if out_dir:
        save_set(with_text, Path(out_dir) / "human.json")
        save_set(without, Path(out_dir) / "human_none.json")
    w_with, w_without = words_of(with_text, bins), words_of(without, bins)

    def group(idx):
        return {"with_text": word_agreement([w_with[i] for i in idx], [ref_words[i] for i in idx]),
                "without": word_agreement([w_without[i] for i in idx],
                                          [ref_words[i] for i in idx])}

    results = {"n_descriptions": len(descriptions), "k": k, "all": group(range(len(rows)))}
    for author in sorted({d.get("author", "?") for d in descriptions}):
        results[f"author:{author}"] = group(
            [i for i, d in enumerate(rows) if d.get("author", "?") == author])
    return results


def _pct(x) -> str:
    return "-" if x is None else f"{x:.0%}"


def print_results(results: dict) -> None:
    print(f"{'group':<16}{'':<12}" + "".join(f"{k:>10}" for k in WORD_KEYS) + f"{'mean':>8}")
    for group, r in results.items():
        if not isinstance(r, dict):
            continue
        for label in ("with_text", "without"):
            cells = "".join(f"{_pct(r[label][k]):>10}" for k in WORD_KEYS)
            print(f"{group:<16}{label:<12}{cells}{_pct(r[label]['mean']):>8}")
    print(f"({results['n_descriptions']} descriptions x {results['k']} samples; share of samples "
          "whose word matches the described phrase's word)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", help="a 'full' (text-conditioned) checkpoint")
    ap.add_argument("--prepare", type=int, metavar="N",
                    help="set up instead of testing: pick N test phrases, write empty rows to "
                         "--descriptions and render the phrases to data/human_eval/clips/")
    ap.add_argument("--authors", nargs="+", default=["A"], help="with --prepare")
    ap.add_argument("--soundfont", default=None, help="with --prepare (default: as feedback)")
    ap.add_argument("--descriptions", default=str(DESCRIPTIONS))
    ap.add_argument("--k", type=int, default=4, help="samples per description")
    ap.add_argument("--guidance", type=float, default=2.0)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/eval/human")
    args = ap.parse_args()
    if args.prepare:
        from src.feedback import default_soundfont
        sf = args.soundfont or default_soundfont()
        rows = prepare(args.prepare, tuple(args.authors), args.seed, args.descriptions,
                       soundfont=sf)
        print(f"{len(rows)} empty rows -> {args.descriptions}")
        print(f"clips -> {CLIPS}/" if sf else "no soundfont found: clips not rendered")
        return
    if not args.ckpt:
        ap.error("--ckpt is required (or use --prepare N)")
    descriptions = load_descriptions(args.descriptions)
    if not descriptions:
        raise SystemExit(f"no descriptions written yet in {args.descriptions}")

    import torch

    from src.generate import load_model
    model = load_model(args.ckpt, "cuda" if torch.cuda.is_available() else "cpu")
    if model.conditioning != "full":
        raise SystemExit(f"{args.ckpt} is a '{model.conditioning}' model: it takes no text")
    out = Path(args.out)
    results = run(model, descriptions, args.k, seed=args.seed,
                  out_dir=out, guidance=args.guidance, temperature=args.temperature,
                  top_p=args.top_p)
    print_results(results)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({"settings": vars(args), "results": results},
                                                 indent=1))
    print(f"results and generated sets -> {out}/")


if __name__ == "__main__":
    main()
