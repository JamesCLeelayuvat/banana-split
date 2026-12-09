"""Evaluation sets: generate over the test phrases' own chords, so models are compared with the
real solos on the same harmony (not on an easy ii-V-I).

    refs = test_refs(100)                      # 100 real test phrases, fixed by seed
    gen  = generate_over(model, refs, texts)   # one sample per ref, over that ref's chords

Every generated phrase records where it came from:
    {"phrase_id": "<ref id>__<tag>", "source_phrase": "<ref id>", "notes", "chords", "bars",
     "text", "meta": {"tempo": <ref's tempo>, "model": <tag>, ...}}
so chord_fit / diversity / control_test can pair it with its reference, and src.render plays it
at the reference's tempo.

A set is saved as a samples.json list of phrases (the same format generate.py writes), so every
eval script also reads generate.py's output, a data/phrases file, or a split name (load_source).

CLI (writes a set to disk):
    python -m src.eval.eval_sets --real --n 100 --out outputs/eval/real.json
    python -m src.eval.eval_sets --ckpt best.pt --tag full --n 100 --text "" \
        --out outputs/eval/full.json
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

SPLITS = ("train", "val", "test")


# ---------------------------------------------------------------- loading

def load_source(src: str | Path) -> list[dict]:
    """A split name, a .json of phrases (a list or one phrase), or a directory of them."""
    if str(src) in SPLITS:
        from src.data.phrases import load_phrases
        return load_phrases(str(src))
    path = Path(src)
    files = sorted(path.glob("*.json")) if path.is_dir() else [path]
    phrases = []
    for f in files:
        data = json.loads(f.read_text())
        phrases.extend(data if isinstance(data, list) else [data])
    return phrases


def save_set(phrases: list[dict], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [{k: v for k, v in p.items() if k != "tokens"} for p in phrases]
    path.write_text(json.dumps(rows, indent=1))
    return path


# ---------------------------------------------------------------- references

def test_refs(n: int | None = 100, seed: int = 0, split: str = "test",
              phrases: list[dict] | None = None) -> list[dict]:
    """n real phrases from `split`, picked at random but fixed by seed (None = all of them).

    Phrases overlap by 2 bars inside a solo, so at most one phrase per (solo, start_bar // 4)
    window is taken: the set doesn't count the same bars twice."""
    pool = phrases if phrases is not None else load_source(split)
    rng = random.Random(seed)
    order = list(range(len(pool)))
    rng.shuffle(order)
    seen, out = set(), []
    for i in order:
        p = pool[i]
        key = (p.get("solo_id"), p.get("start_bar", i) // 4)
        if key in seen:
            continue
        seen.add(key)
        out.append(p)
        if n is not None and len(out) == n:
            break
    return out


def ref_tempo(ref: dict, default: float = 160.0) -> float:
    return float(ref.get("meta", {}).get("tempo") or default)


# ---------------------------------------------------------------- generation

def generate_over(model, refs: list[dict], texts: str | list[str] = "", tag: str = "model",
                  batch_size: int = 50, seed: int = 0, **sample_kwargs) -> list[dict]:
    """One sample per reference phrase, over its own chords, with texts[i] as the description
    (a single string = the same text for every row). sample_kwargs go to sample_batch
    (temperature, top_p, guidance, ...). Same seed and refs -> same random draws, so two
    wordings generated with the same seed are a paired comparison."""
    from src.generate import sample_batch

    texts = [texts] * len(refs) if isinstance(texts, str) else list(texts)
    if len(texts) != len(refs):
        raise ValueError(f"{len(texts)} texts for {len(refs)} reference phrases")
    out = []
    for start in range(0, len(refs), batch_size):
        chunk = refs[start:start + batch_size]
        jobs = [(r["chords"], t) for r, t in zip(chunk, texts[start:start + batch_size])]
        phrases = [ps[0] for ps in sample_batch(model, jobs, n=1, seed=seed + start,
                                                **sample_kwargs)]
        for ref, p in zip(chunk, phrases):
            ref_id = ref.get("phrase_id", f"ref_{start}")
            out.append({"phrase_id": f"{ref_id}__{tag}", "source_phrase": ref_id, **p,
                        "meta": {"tempo": ref_tempo(ref), "model": tag, "text": p["text"],
                                 **sample_kwargs}})
    return out


# ---------------------------------------------------------------- CLI

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="samples.json to write")
    ap.add_argument("--n", type=int, default=100, help="test phrases (default 100)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--ref-seed", type=int, default=0, help="which test phrases are picked")
    ap.add_argument("--real", action="store_true", help="write the real phrases themselves")
    ap.add_argument("--ckpt", help="checkpoint to generate with")
    ap.add_argument("--tag", default="model", help="name for this model in the output")
    ap.add_argument("--text", default="", help="description for every sample")
    ap.add_argument("--guidance", type=float, default=2.0)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    refs = test_refs(args.n, args.ref_seed, args.split)
    if args.real:
        print(f"{len(refs)} real phrases -> {save_set(refs, args.out)}")
        return
    if not args.ckpt:
        ap.error("pass --ckpt (or --real)")
    import torch

    from src.generate import load_model
    model = load_model(args.ckpt, "cuda" if torch.cuda.is_available() else "cpu")
    gen = generate_over(model, refs, args.text, args.tag, seed=args.seed,
                        guidance=args.guidance, temperature=args.temperature, top_p=args.top_p)
    print(f"{len(gen)} samples over {args.split} chords -> {save_set(gen, args.out)}")


if __name__ == "__main__":
    main()
