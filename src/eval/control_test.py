"""Does the caption control the music? Three tests on held-out (test split) prompts.

Q1  Do captions affect the output at all?            -> guidance sweep
    The same prompts sampled at classifier-free guidance 0 (caption removed: the unconditional
    pass only), 1 (the caption, no guidance) and 2, 3. Caption match = share of the features a
    caption mentions that the generated phrase actually has (src/captions/features.py words).
    Guidance 0 is the baseline: what the model produces from the chords alone. Per-prompt match
    at each guidance is compared with guidance 0 by a paired Wilcoxon signed-rank test.

Q2  Does each caption control the feature it names?  -> control test
    One fixed caption frame, "A medium swing tenor sax line ___.", with one phrase swapped
    ("played down low" vs "played up high", "sparse" vs "dense", ...), over the same real test
    chord progressions. For every manipulation, every measured feature is compared between the
    two wordings (Cohen's d, positive = higher under the second wording). The named feature
    should move (the diagonal); the others shouldn't (off-diagonal = entanglement). Also reported:
    how often samples land on the requested word under each wording.

Q3  Does it stay in the jazz idiom?                   -> guardrail, from the guidance sweep
    At each guidance level: on-beat chord-tone rate, notes per phrase, pitch-class entropy,
    unfinished samples, and the distance of each feature's distribution from the real phrases of
    the same prompts (Wasserstein distance in units of the real phrases' standard deviation).

Usage:
    python -m src.eval.control_test --ckpt outputs/checkpoints/<full run>/best.pt
    python -m src.eval.control_test --ckpt ... --quick          # tiny run to check it works
Writes <out>/results.json, <out>/summary.md (tables) and three figures, sweep.png,
tradeoff.png and control.png (redraw in another format: --figures DIR svg). Default out: outputs/control_test/<checkpoint run name>.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from scipy import stats

from src.captions.features import compute_features, load_bins, to_words
from src.data.phrases import load_phrases
from src.dpo import load_caption_data, load_prompts, mentioned
from src.generate import load_model, sample_batch
from src.tokens import remi

ROOT = Path(__file__).resolve().parents[2]
FEATURES = ("register", "density", "contour", "rhythm", "harmony")
FRAME = "A medium swing tenor sax line {}."
# (label, caption feature, measure, (word A, phrase A), (word B, phrase B)); B should raise the measure
CONTROLS = [
    ("register: low -> high", "register", "mean_pitch",
     ("low", "played down low"), ("high", "played up high")),
    ("density: sparse -> dense", "density", "density",
     ("sparse", "that is sparse, with lots of space"), ("dense", "that is dense and busy")),
    ("contour: descending -> ascending", "contour", "slope",
     ("descending", "that descends steadily"), ("ascending", "that ascends steadily")),
    ("rhythm: eighths -> sixteenths", "rhythm", "sixteenth_share",
     ("eighth notes", "in eighth notes"), ("sixteenth runs", "in sixteenth-note runs")),
    ("rhythm: eighths -> triplets", "rhythm", "triplet_share",
     ("eighth notes", "in eighth notes"), ("triplets", "full of triplets")),
    ("harmony: inside -> outside", "harmony", "outside_rate",
     ("inside", "that stays inside the changes"), ("outside", "that plays outside the changes")),
]
MEASURES = ["mean_pitch", "density", "slope", "sixteenth_share", "triplet_share", "outside_rate"]
MEASURE_NAMES = {"mean_pitch": "mean pitch", "density": "notes / beat", "slope": "pitch slope",
                 "sixteenth_share": "16th share", "triplet_share": "triplet share",
                 "outside_rate": "outside rate"}
DIST_MEASURES = MEASURES + ["chord_tone_rate", "range", "rest_fraction", "mean_interval"]
MIN_NOTES = 4


# ---------------------------------------------------------------- sampling and scoring

def generate(model, jobs: list, n: int, guidance: float, args, seed: int) -> list[list[dict]]:
    """n samples per (chords, caption) job, batch_prompts jobs at a time."""
    out = []
    for k in range(0, len(jobs), args.batch_prompts):
        out += sample_batch(model, jobs[k:k + args.batch_prompts], n=n, temperature=args.temperature,
                            top_p=args.top_p, guidance=guidance, seed=seed + k)
    return out


def measure(phrase: dict, bins: dict) -> tuple[dict, dict] | None:
    """(numeric features, feature words) of a finished phrase with enough notes, else None."""
    eos = remi.vocab()[remi.EOS]
    if phrase.get("tokens") and phrase["tokens"][-1] != eos:
        return None
    if len(phrase.get("notes", [])) < MIN_NOTES:
        return None
    feats = compute_features(phrase)
    return feats, to_words(feats, bins)


def pc_entropy(phrases: list[dict]) -> float:
    counts = Counter(n["pitch"] % 12 for p in phrases for n in p.get("notes", []))
    total = sum(counts.values())
    return -sum(c / total * math.log2(c / total) for c in counts.values()) if total else float("nan")


def cohens_d(a: list[float], b: list[float]) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    pooled = math.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((b.mean() - a.mean()) / pooled) if pooled > 0 else float("nan")


def bootstrap_d(a, b, rng: np.random.Generator, n: int = 1000) -> tuple[float, float]:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ds = [cohens_d(rng.choice(a, len(a)), rng.choice(b, len(b))) for _ in range(n)]
    lo, hi = np.nanpercentile(ds, [2.5, 97.5])
    return float(lo), float(hi)


def mean(xs) -> float:
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else float("nan")


# ---------------------------------------------------------------- Q1 + Q3: guidance sweep

def guidance_sweep(model, prompts: list[dict], real: list[dict], bins: dict, args) -> dict:
    real_feats = [compute_features(p) for p in real]
    real_vals = {m: [f[m] for f in real_feats if f[m] is not None] for m in DIST_MEASURES}
    jobs = [(p["chords"], p["caption"]) for p in prompts]
    rows, per_prompt = [], {}
    for g in args.guidance:
        t0 = time.time()
        outs = generate(model, jobs, args.samples, g, args, args.seed)
        matches, feat_hits, ctr, notes, bad, phrases = [], {f: [] for f in FEATURES}, [], [], 0, []
        gen_vals = {m: [] for m in DIST_MEASURES}
        prompt_match = []
        for pr, samples in zip(prompts, outs):
            pm = []
            for s in samples:
                got = measure(s, bins)
                if got is None:         # unfinished or too short: hits none of the requested words
                    bad += 1
                    pm.append(0.0)
                    for f in pr["target"]:
                        feat_hits[f].append(False)
                    continue
                feats, words = got
                hits = [words.get(f) == w for f, w in pr["target"].items()]
                pm.append(sum(hits) / len(hits))
                for f, w in pr["target"].items():
                    feat_hits[f].append(words.get(f) == w)
                ctr.append(feats["chord_tone_rate"])
                notes.append(len(s["notes"]))
                phrases.append(s)
                for m in DIST_MEASURES:
                    if feats[m] is not None:
                        gen_vals[m].append(feats[m])
            prompt_match.append(float(np.mean(pm)))
            matches += pm
        dist = {}
        for m in DIST_MEASURES:
            sd = float(np.std(real_vals[m])) or 1.0
            dist[m] = (stats.wasserstein_distance(gen_vals[m], real_vals[m]) / sd) if gen_vals[m] else float("nan")
        per_prompt[g] = prompt_match
        rows.append({"guidance": g, "caption_match": mean(matches),
                     **{f"match_{f}": mean(h) for f, h in feat_hits.items()},
                     "n_feature_requests": {f: len(h) for f, h in feat_hits.items()},
                     "chord_tone_rate": mean(ctr), "notes_per_phrase": mean(notes),
                     "pitch_class_entropy": pc_entropy(phrases), "unusable_rate": bad / max(1, len(matches)),
                     "dist_to_real": float(np.nanmean(list(dist.values()))), "dist_by_feature": dist})
        print(f"  guidance {g}: caption match {rows[-1]['caption_match']:.3f}, "
              f"chord-tone rate {rows[-1]['chord_tone_rate']:.3f} ({time.time() - t0:.0f}s)", flush=True)
    base = args.guidance[0]
    for r in rows:
        if r["guidance"] == base:
            r["p_vs_baseline"] = None
            continue
        diff = np.array(per_prompt[r["guidance"]]) - np.array(per_prompt[base])
        r["p_vs_baseline"] = float(stats.wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0
    real_row = {"chord_tone_rate": mean(f["chord_tone_rate"] for f in real_feats),
                "notes_per_phrase": mean(len(p["notes"]) for p in real),
                "pitch_class_entropy": pc_entropy(real)}
    return {"baseline_guidance": base, "rows": rows, "real": real_row,
            "n_prompts": len(prompts), "samples_per_prompt": args.samples}


# ---------------------------------------------------------------- Q2: control test

def control_test(model, chords: list[list[str]], bins: dict, args) -> dict:
    rng = np.random.default_rng(args.seed)
    results = []
    for label, feature, measure_key, (word_a, phrase_a), (word_b, phrase_b) in CONTROLS:
        t0 = time.time()
        cap_a, cap_b = FRAME.format(phrase_a), FRAME.format(phrase_b)
        assert mentioned(cap_a) == [feature] and mentioned(cap_b) == [feature], (cap_a, cap_b)
        side = {}
        for name, cap in (("a", cap_a), ("b", cap_b)):
            outs = generate(model, [(c, cap) for c in chords], args.control_samples,
                            args.control_guidance, args, args.seed)
            got = [measure(s, bins) for samples in outs for s in samples]
            side[name] = {"n": len(got), "usable": [g for g in got if g is not None]}
        a, b = side["a"]["usable"], side["b"]["usable"]
        vals = lambda grp, m: [f[m] for f, _ in grp if f[m] is not None]
        effects = {m: cohens_d(vals(a, m), vals(b, m)) for m in MEASURES}
        lo, hi = bootstrap_d(vals(a, measure_key), vals(b, measure_key), rng)
        u = stats.mannwhitneyu(vals(a, measure_key), vals(b, measure_key))
        rate = lambda grp, w: sum(words.get(feature) == w for _, words in grp) / max(1, len(grp))
        results.append({
            "label": label, "feature": feature, "measure": measure_key,
            "caption_a": cap_a, "caption_b": cap_b, "word_a": word_a, "word_b": word_b,
            "n_a": len(a), "n_b": len(b),
            "unusable_a": 1 - len(a) / max(1, side["a"]["n"]),
            "unusable_b": 1 - len(b) / max(1, side["b"]["n"]),
            "mean_a": mean(vals(a, measure_key)), "mean_b": mean(vals(b, measure_key)),
            "d": effects[measure_key], "d_ci": [lo, hi], "p_mannwhitney": float(u.pvalue),
            "hit_b_given_b": rate(b, word_b), "hit_b_given_a": rate(a, word_b),
            "hit_a_given_a": rate(a, word_a), "hit_a_given_b": rate(b, word_a),
            "effects": effects})
        print(f"  {label}: d = {effects[measure_key]:+.2f} [{lo:+.2f}, {hi:+.2f}], "
              f"'{word_b}' {rate(a, word_b):.0%} -> {rate(b, word_b):.0%} ({time.time() - t0:.0f}s)", flush=True)
    return {"guidance": args.control_guidance, "chord_progressions": len(chords),
            "samples_per_caption": len(chords) * args.control_samples, "frame": FRAME, "rows": results}


# ---------------------------------------------------------------- report

def summary_md(res: dict) -> str:
    sw, ct = res["sweep"], res["control"]
    L = [f"# Control test: {res['checkpoint']}", "",
         f"Test-split prompts: {sw['n_prompts']} x {sw['samples_per_prompt']} samples per guidance level; "
         f"temperature {res['settings']['temperature']}, top-p {res['settings']['top_p']}.", "",
         "## Q1: do captions affect the output? (guidance sweep)", "",
         "| Guidance | Caption match | " + " | ".join(FEATURES) + " | p vs guidance 0 |",
         "| --- | --- | " + " | ".join("---" for _ in FEATURES) + " | --- |"]
    for r in sw["rows"]:
        p = "-" if r["p_vs_baseline"] is None else f"{r['p_vs_baseline']:.1e}"
        L.append(f"| {r['guidance']:g} | {r['caption_match']:.3f} | "
                 + " | ".join(f"{r['match_' + f]:.3f}" for f in FEATURES) + f" | {p} |")
    L += ["", "Guidance 0 drops the caption (unconditional pass): the chords-only baseline. "
          "p: paired Wilcoxon signed-rank test on per-prompt caption match.", "",
          "## Q2: does each caption control its feature? (control test)", "",
          f"Frame: \"{ct['frame']}\"; guidance {ct['guidance']:g}; {ct['chord_progressions']} test chord "
          f"progressions, {ct['samples_per_caption']} samples per caption.", "",
          "| Manipulation | Measure | Mean A | Mean B | Cohen's d [95% CI] | p | Word B: under A -> under B |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in ct["rows"]:
        L.append(f"| {r['label']} | {MEASURE_NAMES[r['measure']]} | {r['mean_a']:.3f} | {r['mean_b']:.3f} | "
                 f"{r['d']:+.2f} [{r['d_ci'][0]:+.2f}, {r['d_ci'][1]:+.2f}] | {r['p_mannwhitney']:.1e} | "
                 f"{r['hit_b_given_a']:.0%} -> {r['hit_b_given_b']:.0%} |")
    L += ["", "Off-target effects (Cohen's d of every measure under each manipulation; the named measure is in bold):", "",
          "| Manipulation | " + " | ".join(MEASURE_NAMES[m] for m in MEASURES) + " |",
          "| --- | " + " | ".join("---" for _ in MEASURES) + " |"]
    for r in ct["rows"]:
        cells = [(f"**{r['effects'][m]:+.2f}**" if m == r["measure"] else f"{r['effects'][m]:+.2f}") for m in MEASURES]
        L.append(f"| {r['label']} | " + " | ".join(cells) + " |")
    L += ["", "## Q3: does it stay in the jazz idiom? (guardrail)", "",
          "| Guidance | Chord-tone rate | Notes / phrase | Pitch-class entropy | Unusable samples | Distance to real (SD units) |",
          "| --- | --- | --- | --- | --- | --- |"]
    for r in sw["rows"]:
        L.append(f"| {r['guidance']:g} | {r['chord_tone_rate']:.3f} | {r['notes_per_phrase']:.1f} | "
                 f"{r['pitch_class_entropy']:.3f} | {r['unusable_rate']:.1%} | {r['dist_to_real']:.3f} |")
    rr = sw["real"]
    L += [f"| real phrases | {rr['chord_tone_rate']:.3f} | {rr['notes_per_phrase']:.1f} | "
          f"{rr['pitch_class_entropy']:.3f} | - | 0 |", "",
          "Distance to real: Wasserstein distance between generated and real feature distributions, divided by "
          "the real standard deviation, averaged over " + ", ".join(DIST_MEASURES) + ".", ""]
    return "\n".join(L)


# ---------------------------------------------------------------- figures

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]   # categorical slots 1-5
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def figures(res: dict, out: Path, fmt: str = "png") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
        "axes.edgecolor": GRID, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titleweight": "bold", "axes.titlesize": 11, "axes.titlelocation": "left",
        "legend.frameon": False})
    rows = res["sweep"]["rows"]
    gs = [r["guidance"] for r in rows]

    # Q1: caption match vs guidance, overall and per feature
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    ends = []
    for f, c in zip(FEATURES, SERIES):
        ys = [r[f"match_{f}"] for r in rows]
        ax.plot(gs, ys, color=c, lw=2, marker="o", ms=6, mec="white", mew=1.5, label=f)
        ends.append([ys[-1], f, "normal"])
    ys = [r["caption_match"] for r in rows]
    ax.plot(gs, ys, color=INK, lw=2.5, marker="o", ms=7, mec="white", mew=1.5, label="all requested features")
    ends.append([ys[-1], "all", "bold"])
    ends.sort(key=lambda e: e[0])           # spread end labels so they don't overlap
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.045)
    for y, name, weight in ends:
        ax.annotate(name, (gs[-1], y), xytext=(10, 0), textcoords="offset points", va="center",
                    fontsize=9, color=INK, fontweight=weight, annotation_clip=False)
    ax.set_xticks(gs)
    ax.set_xlim(min(gs) - 0.2, max(gs) + 0.7)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Classifier-free guidance (0 = caption removed)")
    ax.set_ylabel("Share of requested words hit")
    ax.set_title("Caption match by guidance strength")
    ax.legend(loc="lower right", fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out / f"sweep.{fmt}")
    plt.close(fig)

    # Q3: control vs idiom trade-off
    fig, ax = plt.subplots(figsize=(6, 4.2), dpi=150)
    xs, ys = [r["caption_match"] for r in rows], [r["chord_tone_rate"] for r in rows]
    ax.plot(xs, ys, color=SERIES[0], lw=2, marker="o", ms=8, mec="white", mew=2)
    for g, x, y in zip(gs, xs, ys):
        ax.annotate(f"guidance {g:g}", (x, y), xytext=(6, 6), textcoords="offset points", fontsize=9, color=INK)
    real = res["sweep"]["real"]["chord_tone_rate"]
    ax.axhline(real, color=INK2, lw=1.2, ls="--")
    ax.annotate(f"real phrases {real:.3f}", (ax.get_xlim()[0], real), xytext=(4, 4),
                textcoords="offset points", fontsize=9, color=INK2)
    ax.set_xlabel("Caption match")
    ax.set_ylabel("On-beat chord-tone rate")
    ax.set_title("Does stronger text control cost harmonic fit?")
    fig.tight_layout()
    fig.savefig(out / f"tradeoff.{fmt}")
    plt.close(fig)

    # Q2: effect-size matrix
    ct = res["control"]["rows"]
    mat = np.array([[r["effects"][m] for m in MEASURES] for r in ct])
    lim = 3.0                                    # |d| >= 3 shows at full colour; cells print exact values
    cmap = LinearSegmentedColormap.from_list("div", ["#a8282a", "#ec4647", "#efefef", "#257de0", "#0e3d7e"])
    fig, ax = plt.subplots(figsize=(8.5, 3.9), dpi=150)
    ax.imshow(mat, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
    ax.grid(False)
    ax.set_xticks(range(len(MEASURES)), [MEASURE_NAMES[m] for m in MEASURES])
    ax.set_yticks(range(len(ct)), [r["label"] for r in ct])
    ax.tick_params(length=0)
    for i, r in enumerate(ct):
        for j, m in enumerate(MEASURES):
            v = mat[i, j]
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=9,
                    color="white" if abs(v) > lim * 0.75 else INK,
                    fontweight="bold" if m == r["measure"] else "normal")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Effect of swapping one caption phrase (Cohen's d)\n"
                 "bold = the feature the caption names; colour saturates at |d| = 3", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / f"control.{fmt}")
    plt.close(fig)


# ---------------------------------------------------------------- main

def main():
    import sys
    if len(sys.argv) in (3, 4) and sys.argv[1] == "--figures":   # redraw: --figures DIR [png|svg|pdf]
        out = Path(sys.argv[2])
        figures(json.loads((out / "results.json").read_text(encoding="utf-8")), out,
                sys.argv[3] if len(sys.argv) == 4 else "png")
        return
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", required=True, help="a conditioning='full' checkpoint")
    ap.add_argument("--out", help="default: outputs/control_test/<run name>")
    ap.add_argument("--split", default="test")
    ap.add_argument("--prompts", type=int, default=200, help="sweep prompts")
    ap.add_argument("--samples", type=int, default=4, help="sweep samples per prompt")
    ap.add_argument("--guidance", type=float, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--chords", type=int, default=40, help="control-test chord progressions")
    ap.add_argument("--control-samples", type=int, default=5, help="samples per progression and caption")
    ap.add_argument("--control-guidance", type=float, default=2.0)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--batch-prompts", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="tiny run: 8 prompts, 4 progressions")
    args = ap.parse_args()
    if args.quick:
        args.prompts, args.samples, args.chords, args.control_samples = 8, 2, 4, 2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = Path(args.ckpt)
    model = load_model(ROOT / ckpt, device)
    if model.conditioning != "full":
        raise SystemExit(f"{ckpt} has conditioning={model.conditioning!r}; the control test needs 'full'")
    out = Path(args.out) if args.out else ROOT / "outputs" / "control_test" / ckpt.parent.name
    out.mkdir(parents=True, exist_ok=True)

    captions, words = load_caption_data()
    bins = load_bins()
    prompts = load_prompts(args.split, captions, words, FEATURES, None, random.Random(args.seed))
    by_id = {p["phrase_id"]: p for p in load_phrases(args.split)}
    sweep_prompts = prompts[:args.prompts]
    real = [by_id[p["phrase_id"]] for p in sweep_prompts]
    chords = [p["chords"] for p in prompts[-args.chords:]]   # different phrases from the sweep's
    print(f"{ckpt} on {device}: {len(sweep_prompts)} sweep prompts, {len(chords)} control progressions")

    t0 = time.time()
    print("Q1/Q3 guidance sweep")
    sweep = guidance_sweep(model, sweep_prompts, real, bins, args)
    print("Q2 control test")
    control = control_test(model, chords, bins, args)
    res = {"checkpoint": str(args.ckpt), "split": args.split,
           "settings": {k: getattr(args, k) for k in ("temperature", "top_p", "seed", "guidance",
                                                      "control_guidance", "samples", "control_samples")},
           "seconds": time.time() - t0, "sweep": sweep, "control": control}
    (out / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    md = summary_md(res)
    (out / "summary.md").write_text(md, encoding="utf-8")
    figures(res, out)
    print("\n" + md)
    print(f"wrote {out}/results.json, summary.md, sweep.png, tradeoff.png, control.png "
          f"({res['seconds']:.0f}s)")


if __name__ == "__main__":
    main()
