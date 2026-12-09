"""DPO post-training: make a trained 'full' model follow its captions, scored by features.py.

Usage: python -m src.dpo --ckpt outputs/checkpoints/<run>/best.pt [--config configs/dpo.yaml]

Each round:
1. Prompts: Weimar training phrases, each giving its chords and one of its captions.
2. Generate `samples_per_prompt` phrases per prompt with the current model.
3. Score each with `reward`: does the phrase have the feature words the caption asks for
   (features.py measures them with the same definitions the captions were written from), plus
   a bonus for on-beat chord tones.
4. The best and worst sample of each prompt become a (chosen, rejected) pair, if their rewards
   differ by at least `min_reward_gap`.
5. Train on the pairs with the DPO loss against a frozen copy of the starting model:
       margin = (log p(chosen) - log p_ref(chosen)) - (log p(rejected) - log p_ref(rejected))
       loss   = -log sigmoid(beta * margin)
   log p is the summed token log-probability of the whole phrase (seq_logprob).

Every `eval_every` steps, held-out prompts (validation split) are sampled with the guidance used
at inference and scored the same way; Weimar validation loss is tracked to catch forgetting.
Everything goes to W&B (job type 'dpo'). The best checkpoint (by eval reward) is saved in
train.py's format, so src.generate loads it unchanged.

Which features a caption "asks for": a feature counts when the caption mentions any of its words
(e.g. "down low" mentions register), and the target is the word the phrase the caption was
written from actually has. Captions describe a few features each, so a reward that checked all of
them would reward imitating the original phrase rather than following the text.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from src.captions.features import compute_features, load_bins, to_words
from src.data.chords import parse
from src.data.dataset import PhraseDataset, collate, load_captions
from src.data.phrases import load_phrases
from src.generate import load_model, sample_batch
from src.model.solo_model import SoloModel
from src.tokens import chord_vocab, remi
from src.train import Logger, evaluate

ROOT = Path(__file__).resolve().parents[1]

# Words that show a caption talks about a feature. Matching is on lower-cased substrings.
MENTIONS = {
    "register": ("low", "middle", "mid-register", "high", "register"),
    "density": ("sparse", "spare", "moderate", "dense", "busy", "packed", "few notes"),
    "contour": ("ascend", "rising", "rises", "climb", "upward", "descend", "falling", "falls",
                "downward", "level", "flat", "steady", "arch"),
    "rhythm": ("triplet", "sixteenth", "16th", "eighth", "8th"),
    "harmony": ("inside", "chord tone", "diatonic", "chromatic", "outside"),
}


# ---------------------------------------------------------------- reward

def mentioned(caption: str, features=tuple(MENTIONS)) -> list[str]:
    """Features (of `features`) the caption talks about."""
    text = caption.lower()
    return [f for f in features if any(w in text for w in MENTIONS[f])]


def reward(phrase: dict, target: dict, bins: dict, chord_tone_weight: float = 0.5) -> dict:
    """Score a generated phrase. target: {feature: word} the caption asks for.

    Returns {"reward", "match" (share of target words hit, or None), "chord_tone_rate",
    "words"}. A phrase with fewer than 3 notes scores 0 (nothing to measure)."""
    if len(phrase.get("notes", [])) < 3:
        return {"reward": 0.0, "match": 0.0 if target else None, "chord_tone_rate": 0.0,
                "words": {}}
    feats = compute_features(phrase)
    words = to_words(feats, bins)
    match = (sum(words.get(k) == v for k, v in target.items()) / len(target)) if target else None
    ctr = feats["chord_tone_rate"] or 0.0
    return {"reward": (match or 0.0) + chord_tone_weight * ctr, "match": match,
            "chord_tone_rate": ctr, "words": words}


# ---------------------------------------------------------------- prompts and pairs

def load_caption_data() -> tuple[dict, dict]:
    """(captions, words): phrase_id -> its captions, and -> its feature words (features.jsonl)."""
    with open(ROOT / "configs" / "data.yaml") as f:
        paths = yaml.safe_load(f)["paths"]
    captions = load_captions(ROOT / paths["captions"])
    words = {}
    with open(ROOT / paths["features"] / "features.jsonl", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            words[row["phrase_id"]] = row["words"]
    return captions, words


def load_prompts(split: str, captions: dict, words: dict, features, n: int | None,
                 rng: random.Random) -> list[dict]:
    """Prompts {phrase_id, chords, caption, target} from a split's captioned phrases."""
    prompts = []
    for p in load_phrases(split):
        pid = p["phrase_id"]
        if pid not in captions or pid not in words:
            continue
        caption = rng.choice(captions[pid])
        target = {f: words[pid][f] for f in mentioned(caption, features) if words[pid].get(f)}
        if target:
            prompts.append({"phrase_id": pid, "chords": p["chords"], "caption": caption,
                            "target": target})
    rng.shuffle(prompts)
    return prompts[:n] if n else prompts


def to_item(tokens: list[int], chords: list[str], caption: str) -> dict:
    """A generated token sequence -> one dataset item for collate()."""
    bar_pos, beat = remi.token_context(tokens)
    return {"ids": tokens, "bar_pos": bar_pos, "beat": beat, "caption": caption,
            "chord_ids": [chord_vocab.chord_to_id(parse(c)) for c in chords]}


def _sample_prompts(model: SoloModel, prompts: list[dict], n: int, temperature: float,
                    top_p: float, guidance: float, seed: int, cfg: dict, what: str):
    """Yield n samples per prompt, generating gen_batch prompts at a time."""
    size = cfg.get("gen_batch", 32)
    t0 = time.time()
    for k in range(0, len(prompts), size):
        chunk = prompts[k:k + size]
        yield from sample_batch(model, [(p["chords"], p["caption"]) for p in chunk], n=n,
                                temperature=temperature, top_p=top_p, guidance=guidance,
                                seed=seed + k)
        done = min(k + size, len(prompts))
        print(f"  {what}: {done}/{len(prompts)} prompts ({time.time() - t0:.0f}s)", flush=True)


def make_pairs(model: SoloModel, prompts: list[dict], bins: dict, cfg: dict, seed: int) -> tuple[list, dict]:
    """Sample, score, and keep (chosen, rejected) items per prompt. Returns (pairs, stats)."""
    eos = remi.vocab()[remi.EOS]
    pairs, best, worst, all_r = [], [], [], []
    for pr, outs in zip(prompts, _sample_prompts(model, prompts, cfg["samples_per_prompt"],
                                                 cfg["temperature"], cfg["top_p"],
                                                 cfg["gen_guidance"], seed, cfg, "pairs")):
        outs = [o for o in outs if o["tokens"][-1] == eos]  # unfinished samples can't be scored
        if len(outs) < 2:
            continue
        scored = sorted(((reward(o, pr["target"], bins, cfg["chord_tone_weight"])["reward"], o)
                         for o in outs), key=lambda x: x[0])
        all_r += [r for r, _ in scored]
        (r_lo, lo), (r_hi, hi) = scored[0], scored[-1]
        if r_hi - r_lo >= cfg["min_reward_gap"]:
            pairs.append((to_item(hi["tokens"], pr["chords"], pr["caption"]),
                          to_item(lo["tokens"], pr["chords"], pr["caption"])))
            best.append(r_hi)
            worst.append(r_lo)
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    return pairs, {"gen/pairs": len(pairs), "gen/prompts": len(prompts),
                   "gen/mean_reward": mean(all_r), "gen/chosen_reward": mean(best),
                   "gen/rejected_reward": mean(worst)}


# ---------------------------------------------------------------- loss

def seq_logprob(model: SoloModel, batch: dict) -> torch.Tensor:
    """Summed log-probability of each sequence given its chords and caption: [B].
    The same teacher-forced forward pass as train.lm_loss, kept per sequence."""
    inp = {**batch, **{k: batch[k][:, :-1] for k in ("ids", "bar_pos", "beat")}}
    target = batch["ids"][:, 1:]
    logp = model(inp).float().log_softmax(-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
    return (logp * target.ne(remi.pad_id())).sum(1)


def dpo_loss(pi_w, pi_l, ref_w, ref_l, beta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """(mean loss, per-pair margin). w = chosen, l = rejected; ref_* are constants."""
    margin = (pi_w - ref_w) - (pi_l - ref_l)
    return -F.logsigmoid(beta * margin).mean(), margin


def pair_logprobs(model: SoloModel, chosen: list[dict], rejected: list[dict], device) -> tuple:
    """Chosen and rejected log-probs from one forward pass over both, on `device`."""
    both = {k: v.to(device) if torch.is_tensor(v) else v for k, v in collate(chosen + rejected).items()}
    lp = seq_logprob(model, both)
    return lp[:len(chosen)], lp[len(chosen):]


# ---------------------------------------------------------------- evaluation

def pitch_class_entropy(phrases: list[dict]) -> float:
    counts = Counter(n["pitch"] % 12 for p in phrases for n in p.get("notes", []))
    total = sum(counts.values())
    return -sum(c / total * math.log2(c / total) for c in counts.values()) if total else 0.0


@torch.no_grad()
def eval_policy(model: SoloModel, prompts: list[dict], bins: dict, cfg: dict) -> tuple[dict, list]:
    """Sample held-out prompts as at inference and score them. Returns (metrics, table rows)."""
    rewards, matches, ctrs, phrases, rows = [], [], [], [], []
    per_feature = {f: [] for f in MENTIONS}
    for pr, outs in zip(prompts, _sample_prompts(model, prompts, cfg["eval_samples"],
                                                 cfg["eval_temperature"], cfg["top_p"],
                                                 cfg["eval_guidance"], 10_000, cfg, "eval")):
        for o in outs:
            r = reward(o, pr["target"], bins, cfg["chord_tone_weight"])
            rewards.append(r["reward"])
            ctrs.append(r["chord_tone_rate"])
            if r["match"] is not None:
                matches.append(r["match"])
            for f, want in pr["target"].items():
                per_feature[f].append(r["words"].get(f) == want)
            phrases.append(o)
        rows.append([pr["caption"], str(pr["target"]),
                     str({f: r["words"].get(f) for f in pr["target"]}), round(r["reward"], 3)])
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    metrics = {"eval/reward": mean(rewards), "eval/caption_match": mean(matches),
               "eval/chord_tone_rate": mean(ctrs),
               "eval/pitch_class_entropy": pitch_class_entropy(phrases),
               "eval/notes_per_phrase": mean([len(p.get("notes", [])) for p in phrases])}
    for f, hits in per_feature.items():
        if hits:
            metrics[f"eval/match_{f}"] = mean(hits)
    return metrics, rows


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description="DPO post-training with feature-based rewards")
    ap.add_argument("--ckpt", required=True, help="a conditioning='full' best.pt from train.py")
    ap.add_argument("--config", default="configs/dpo.yaml")
    ap.add_argument("--checkpoint-dir", help="override checkpoint_dir (e.g. on Google Drive)")
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--n-prompts", type=int, help="override n_prompts (quick runs)")
    ap.add_argument("--rounds", type=int, help="override rounds")
    args = ap.parse_args()
    with open(ROOT / args.config) as f:
        cfg = yaml.safe_load(f)
    for key in ("checkpoint_dir", "n_prompts", "rounds"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)

    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- models: policy (trained) and frozen reference
    ckpt_path = ROOT / args.ckpt
    base = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if base["conditioning"] != "full":
        raise SystemExit(f"DPO needs a conditioning='full' model (captions); got {base['conditioning']!r}")
    model = load_model(ckpt_path, device)
    ref = copy.deepcopy(model).eval().requires_grad_(False)  # frozen, its text projection too
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, cfg["warmup_steps"])))

    # ---- data: prompts, held-out prompts, Weimar val loss
    captions, words = load_caption_data()
    bins = load_bins()
    rng = random.Random(cfg["seed"])
    features = tuple(cfg["reward_features"])
    eval_prompts = load_prompts("val", captions, words, features, cfg["eval_prompts"], rng)
    val_phrases = load_phrases("val")[:cfg.get("val_max_phrases")]  # None = the whole split
    val_set = PhraseDataset(val_phrases, base["model_cfg"]["max_len"] + 1,
                            captions=captions, random_caption=False)
    val_loader = DataLoader(val_set, cfg["batch_size"], shuffle=False, collate_fn=collate)

    # ---- logging
    run_name = f"dpo-{ckpt_path.parent.name}-{time.strftime('%m%d-%H%M')}"
    log_cfg = {**cfg, "conditioning": "full", "data": "weimar", "job_type": "dpo",
               "init_from": str(args.ckpt)}
    logger = Logger(log_cfg, base["model_cfg"], run_name, cfg.get("log") == "wandb" and not args.no_wandb)
    ckpt_dir = ROOT / cfg["checkpoint_dir"] / run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    print(f"{run_name}: {len(eval_prompts)} held-out prompts, device {device}")

    def run_eval(step: int) -> float:
        model.eval()
        metrics, rows = eval_policy(model, eval_prompts, bins, cfg)
        metrics["eval/weimar_val_loss"] = evaluate(model, val_loader, device)
        model.eval()  # evaluate() switches back to train mode
        logger.log(metrics, step)
        print(f"step {step}: " + "  ".join(f"{k.split('/')[1]} {v:.3f}" for k, v in metrics.items()))
        if logger.run:
            import wandb
            logger.run.log({"eval/samples": wandb.Table(
                columns=["caption", "asked", "got", "reward"], data=rows[:32])}, step=step)
        return metrics["eval/reward"]

    def save(name: str, step: int, metric: float):
        torch.save({"model": model.state_dict(), "model_cfg": base["model_cfg"],
                    "train_cfg": {**base["train_cfg"], "dpo": cfg}, "conditioning": "full",
                    "step": step, "eval_reward": metric, "init_from": str(args.ckpt)},
                   ckpt_dir / name)

    step = 0
    best = score = run_eval(step)
    save("best.pt", step, best)
    logger.summary(start_eval_reward=best)
    bs = cfg["batch_size"]
    for rnd in range(cfg["rounds"]):
        # ---- generate pairs with the current policy (no dropout while sampling)
        model.eval()
        t0 = time.time()
        prompts = load_prompts("train", captions, words, features, cfg["n_prompts"],
                               random.Random(cfg["seed"] + rnd))
        pairs, stats = make_pairs(model, prompts, bins, cfg, seed=cfg["seed"] * 1000 + rnd * 100_000)
        stats["gen/seconds"] = time.time() - t0
        stats["round"] = rnd
        logger.log(stats, step)
        print(f"round {rnd}: {stats['gen/pairs']} pairs from {stats['gen/prompts']} prompts "
              f"(chosen {stats['gen/chosen_reward']:.3f} vs rejected {stats['gen/rejected_reward']:.3f}, "
              f"{stats['gen/seconds']:.0f}s)")
        if not pairs:
            continue

        # ---- DPO on the pairs; dropout stays off so policy and reference compare like for like
        model.eval()
        for epoch in range(cfg["epochs_per_round"]):
            random.Random(cfg["seed"] + rnd * 100 + epoch).shuffle(pairs)
            for i in range(0, len(pairs), bs):
                chunk = pairs[i:i + bs]
                chosen, rejected = [c for c, _ in chunk], [r for _, r in chunk]
                pi_w, pi_l = pair_logprobs(model, chosen, rejected, device)
                with torch.no_grad():
                    ref_w, ref_l = pair_logprobs(ref, chosen, rejected, device)
                loss, margin = dpo_loss(pi_w, pi_l, ref_w, ref_l, cfg["beta"])
                opt.zero_grad()
                loss.backward()
                gnorm = torch.nn.utils.clip_grad_norm_(params, cfg["grad_clip"]).item()
                opt.step()
                sched.step()
                step += 1
                logger.log({"dpo/loss": loss.item(), "dpo/margin": margin.mean().item(),
                            "dpo/accuracy": (margin > 0).float().mean().item(),
                            "dpo/chosen_gain": (pi_w - ref_w).mean().item(),
                            "dpo/rejected_gain": (pi_l - ref_l).mean().item(),
                            "train/lr": sched.get_last_lr()[0], "train/grad_norm": gnorm,
                            "round": rnd, "epoch": epoch}, step)
                if step % cfg["eval_every"] == 0:
                    score = run_eval(step)
                    if score > best:
                        best = score
                        save("best.pt", step, best)
                        logger.summary(best_eval_reward=best, best_step=step)
        if step % cfg["eval_every"]:  # end of round, unless this step was just evaluated
            score = run_eval(step)
            if score > best:
                best = score
                save("best.pt", step, best)
                logger.summary(best_eval_reward=best, best_step=step)
    save("last.pt", step, score)
    print(f"best eval reward {best:.3f} -> {ckpt_dir / 'best.pt'}")
    logger.finish()



if __name__ == "__main__":
    main()
