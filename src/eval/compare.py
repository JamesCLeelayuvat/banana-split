"""Compare models on the test split: one table with test loss, chord fit and diversity for every
model, next to the real phrases (the ceiling).

    python -m src.eval.compare --model full=best.pt --model chords=chords.pt \
        --model none=uncond.pt --n 100

Steps:
1. Pick n real test phrases (eval_sets.test_refs). They are the "real" row, and their chords are
   what every model plays over, so all rows face the same harmony.
2. Each model generates one sample per phrase. A 'full' model gets that phrase's first caption
   (from captions.jsonl) as its description, or no text with --no-text / when the captions
   aren't there; other models get no text.
3. Test loss / perplexity of each model on the whole test split (teacher forcing, no
   augmentation, the first caption per phrase for a 'full' model).
4. chord_fit and diversity on every set.

Everything lands in --out: real.json, <tag>.json (listen with src.render --index i), results.json.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import yaml

from src.eval import chord_fit, diversity
from src.eval.eval_sets import generate_over, load_source, save_set, test_refs

ROOT = Path(__file__).resolve().parents[2]


def captions_path() -> Path:
    with open(ROOT / "configs" / "data.yaml") as f:
        return ROOT / yaml.safe_load(f)["paths"]["captions"]


def load_first_captions() -> dict[str, str] | None:
    path = captions_path()
    if not path.exists():
        return None
    from src.data.dataset import load_captions
    return {pid: caps[0] for pid, caps in load_captions(path).items() if caps}


def test_loss(model, captions: dict[str, str] | None, batch_size: int = 32) -> float:
    """Mean per-token cross-entropy on the test split (train.evaluate's definition)."""
    from torch.utils.data import DataLoader

    from src.data.dataset import PhraseDataset, collate
    from src.train import evaluate

    device = next(model.parameters()).device
    phrases = load_source("test")
    caps = None
    if captions and model.conditioning == "full":  # a phrase without a caption gets ""
        caps = {p["phrase_id"]: [captions.get(p["phrase_id"], "")] for p in phrases}
    ds = PhraseDataset(phrases, model.decoder.max_len + 1, captions=caps, random_caption=False)
    return evaluate(model, DataLoader(ds, batch_size=batch_size, collate_fn=collate), device)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", action="append", default=[], metavar="TAG=CKPT",
                    help="a model to compare (repeat for each)")
    ap.add_argument("--n", type=int, default=100, help="test phrases to generate over")
    ap.add_argument("--ref-seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--guidance", type=float, default=2.0)
    ap.add_argument("--no-text", action="store_true", help="full models also get no text")
    ap.add_argument("--no-loss", action="store_true", help="skip the test-loss pass")
    ap.add_argument("--anticipation", type=int, default=0, help="see chord_fit")
    ap.add_argument("--out", default="outputs/eval/compare")
    args = ap.parse_args()
    if not args.model:
        ap.error("pass at least one --model TAG=CKPT")

    import torch

    from src.generate import load_model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    refs = test_refs(args.n, args.ref_seed)
    sets = {"real": refs}
    save_set(refs, out / "real.json")
    captions = None if args.no_text else load_first_captions()
    if captions is None and not args.no_text:
        print(f"note: no captions at {captions_path()}: full models get no text")

    losses = {}
    for spec in args.model:
        tag, _, ckpt = spec.partition("=")
        model = load_model(ckpt, device)
        texts = ""
        if model.conditioning == "full" and captions:
            texts = [captions.get(r["phrase_id"], "") for r in refs]
        sets[tag] = generate_over(model, refs, texts, tag, seed=args.seed, guidance=args.guidance)
        save_set(sets[tag], out / f"{tag}.json")
        if not args.no_loss:
            losses[tag] = test_loss(model, captions)
        print(f"{tag}: {len(sets[tag])} samples ({model.conditioning})")

    index = diversity.TrainIndex(load_source("train"))
    fit = {t: chord_fit.evaluate(s, anticipation=args.anticipation) for t, s in sets.items()}
    div = {t: diversity.evaluate(s, index) for t, s in sets.items()}

    if losses:
        print("\ntest loss (per token, teacher forcing)")
        for tag, loss in losses.items():
            print(f"  {tag:<12}{loss:.3f}   perplexity {math.exp(loss):.2f}")
    print("\nchord fit")
    chord_fit.print_table(fit)
    print("\ndiversity and copying")
    diversity.print_table(div)

    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(
        {"settings": vars(args), "test_loss": losses, "chord_fit": fit, "diversity": div},
        indent=1))
    print(f"\nsets and results -> {out}/")


if __name__ == "__main__":
    main()
