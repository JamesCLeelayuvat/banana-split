"""Blind A/B listening test: the original model vs. the DPO model on the same prompts.

Each pair is one held-out prompt (chords + caption), one sample from each model with the same
seed, rendered over the same backing. Which model is A and which is B is shuffled, balanced
(half the pairs each way), and recorded only in key.json.

    # 1. make the test (clips, a listening page, the answer key)
    python -m src.eval.blind_test prepare --before <orig>/best.pt --after <dpo>/best.pt \
        [--pairs 20] [--soundfont path/to.sf2] [--out outputs/listening_test/<name>]

    # 2. send listeners the folder minus key.json. They open index.html, pick A / B / no
    #    preference for each pair and press "Download answers" (answers_<name>.csv).

    # 3. score every listener's answers against the key
    python -m src.eval.blind_test score outputs/listening_test/<name> answers_*.csv

Two questions per pair: which clip better matches the description (did DPO help?), and which
sounds more musical (did DPO break anything?). The score step reports, per question, how often
the DPO model was preferred and an exact two-sided binomial p-value (no-preference answers left
out), per listener, per caption feature, and how often listeners agreed with the automatic reward.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import torch

from src.captions.features import load_bins
from src.dpo import load_caption_data, load_prompts, reward
from src.generate import load_model, sample_batch
from src.render import render_phrase
from src.tokens import remi

ROOT = Path(__file__).resolve().parents[2]
QUESTIONS = {
    "match": "Which clip better matches the description?",
    "musical": "Which clip sounds more musical?",
}
CHOICES = ("A", "B", "same")
MIN_NOTES = 4


# ---------------------------------------------------------------- helpers

def chords_text(chords: list[str]) -> str:
    """Per-beat chords -> 'Dm7 G7 | Cmaj7 | ...' (one symbol per change within each bar)."""
    bars = []
    for i in range(0, len(chords), remi.BEATS_PER_BAR):
        bar = []
        for c in chords[i:i + remi.BEATS_PER_BAR]:
            if not bar or bar[-1] != c:
                bar.append(c)
        bars.append(" ".join(readable(c) for c in bar))
    return " | ".join(bars)


def readable(symbol: str) -> str:
    """Weimar chord spelling -> the usual lead-sheet one: Cj7 -> Cmaj7, F-7 -> Fm7, Eo -> Edim."""
    return symbol.replace("j7", "maj7").replace("-", "m").replace("o7", "dim7").replace("o", "dim")


def balanced_sides(n: int, rng: random.Random) -> list[str]:
    """Which side ('A' or 'B') the DPO model is on, for each of n pairs: half each, shuffled."""
    sides = ["A"] * (n // 2) + ["B"] * (n - n // 2)
    rng.shuffle(sides)
    return sides


def binom_p(k: int, n: int) -> float:
    """Exact two-sided binomial test of k successes in n trials against p = 0.5."""
    if n == 0:
        return 1.0
    lo = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(lo + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def usable(o: dict) -> bool:
    eos = remi.vocab()[remi.EOS]
    return o["tokens"][-1] == eos and len(o.get("notes", [])) >= MIN_NOTES


# ---------------------------------------------------------------- prepare

def prepare(args) -> Path:
    soundfont = args.soundfont or os.environ.get("SOUNDFONT")
    if not soundfont:
        raise SystemExit("no soundfont: pass --soundfont or set $SOUNDFONT")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out or ROOT / "outputs" / "listening_test" / time.strftime("test-%m%d-%H%M"))
    if (out / "key.json").exists():
        raise SystemExit(f"{out} already holds a test; pass a new --out")
    clips = out / "clips"
    clips.mkdir(parents=True, exist_ok=True)

    # prompts: held-out phrases whose caption asks for something measurable; extra, since some
    # samples come out too short to judge
    captions, words = load_caption_data()
    bins = load_bins()
    rng = random.Random(args.seed)
    prompts = load_prompts(args.split, captions, words, ("register", "density", "contour",
                                                         "rhythm", "harmony"),
                           args.pairs * 3, rng)
    jobs = [(p["chords"], p["caption"]) for p in prompts]

    outs = {}
    for name, ckpt in (("before", args.before), ("after", args.after)):
        model = load_model(ROOT / ckpt, device)
        if model.conditioning != "full":
            raise SystemExit(f"{ckpt} has conditioning={model.conditioning!r}; captions need 'full'")
        print(f"sampling {len(jobs)} prompts from {name}: {ckpt}", flush=True)
        outs[name] = [o[0] for o in sample_batch(model, jobs, n=1, temperature=args.temperature,
                                                 top_p=args.top_p, guidance=args.guidance,
                                                 seed=args.seed)]
        del model

    keep = [i for i in range(len(prompts)) if usable(outs["before"][i]) and usable(outs["after"][i])]
    if len(keep) < args.pairs:
        print(f"only {len(keep)} prompts gave a usable sample from both models")
    keep = keep[:args.pairs]
    sides = balanced_sides(len(keep), rng)

    key, sheet = [], []
    for n, (i, side) in enumerate(zip(keep, sides), 1):
        pr, pid = prompts[i], f"{n:02d}"
        clip = {side: outs["after"][i], ("B" if side == "A" else "A"): outs["before"][i]}
        for letter in ("A", "B"):  # same backing seed for both clips of a pair
            render_phrase(clip[letter], clips, soundfont, tempo=args.tempo,
                          name=f"pair{pid}_{letter}", seed=n)
        r = {m: reward(outs[m][i], pr["target"], bins) for m in ("before", "after")}
        key.append({"pair": pid, "dpo_side": side, "caption": pr["caption"],
                    "chords": chords_text(pr["chords"]), "phrase_id": pr["phrase_id"],
                    "asked": pr["target"],
                    "got_before": {f: r["before"]["words"].get(f) for f in pr["target"]},
                    "got_after": {f: r["after"]["words"].get(f) for f in pr["target"]},
                    "reward_before": r["before"]["reward"], "reward_after": r["after"]["reward"]})
        sheet.append({"pair": pid, "caption": pr["caption"], "chords": chords_text(pr["chords"]),
                      "A": f"clips/pair{pid}_A.wav", "B": f"clips/pair{pid}_B.wav"})
        print(f"  pair {pid} rendered", flush=True)

    with open(out / "key.json", "w", encoding="utf-8") as f:
        json.dump({"before": str(args.before), "after": str(args.after),
                   "settings": {k: getattr(args, k) for k in ("temperature", "top_p", "guidance",
                                                              "tempo", "seed", "split")},
                   "pairs": key}, f, indent=2)
    with open(out / "sheet.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["pair", "caption", "chords", "A", "B"])
        w.writeheader()
        w.writerows(sheet)
    (out / "index.html").write_text(page(sheet, out.name), encoding="utf-8")
    print(f"\n{len(key)} pairs in {out}\n"
          f"Give listeners index.html, sheet.csv and clips/ (NOT key.json).")
    return out


def page(sheet: list[dict], test_id: str = "test") -> str:
    """A self-contained listening page; answers stay in the browser until downloaded."""
    data = json.dumps(sheet)
    questions = json.dumps(QUESTIONS)
    storage_key = json.dumps("blindtest:" + test_id)
    return """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Listening test</title>
<style>
 body{font:16px/1.5 system-ui,sans-serif;max-width:760px;margin:2em auto;padding:0 1em;color:#222}
 .pair{border:1px solid #ccc;border-radius:8px;padding:1em;margin:1em 0}
 .pair.done{border-color:#4a4}
 .caption{font-size:1.1em;font-weight:600}
 .chords{color:#666;font-family:monospace}
 .clips{display:flex;gap:1em;margin:.6em 0;flex-wrap:wrap}
 .clips div{flex:1;min-width:260px}
 audio{width:100%}
 .q{margin:.3em 0}
 label{margin-right:1em;white-space:nowrap}
 button{font-size:1em;padding:.5em 1.2em}
 #status{margin-left:1em;color:#666}
</style></head><body>
<h1>Listening test</h1>
<p>Each pair is two short jazz phrases over the same chords, generated for the description shown.
Listen to both (as often as you like), then answer both questions. Answers are saved in this
browser as you go; press <b>Download answers</b> at the end and send the file back.</p>
<p><label>Your name or initials: <input id="who" required></label></p>
<div id="pairs"></div>
<p><button id="dl">Download answers</button><span id="status"></span></p>
<script>
const SHEET = """ + data + """;
const QUESTIONS = """ + questions + """;
const KEY = """ + storage_key + """;
const CHOICES = [["A","A"],["B","B"],["same","No preference"]];
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const store = JSON.parse(localStorage.getItem(KEY) || "{}");
const save = () => localStorage.setItem(KEY, JSON.stringify(store));
const who = document.getElementById("who");
who.value = store.who || "";
who.oninput = () => { store.who = who.value; save(); };
const root = document.getElementById("pairs");
for (const p of SHEET) {
  const div = document.createElement("div");
  div.className = "pair";
  let html = `<div>Pair ${p.pair} of ${SHEET.length}</div>
    <div class="caption">&ldquo;${esc(p.caption)}&rdquo;</div>
    <div class="chords">${esc(p.chords)}</div>
    <div class="clips"><div>A<audio controls preload="none" src="${p.A}"></audio></div>
    <div>B<audio controls preload="none" src="${p.B}"></audio></div></div>`;
  for (const [q, text] of Object.entries(QUESTIONS)) {
    html += `<div class="q">${text}<br>` + CHOICES.map(([v, l]) =>
      `<label><input type="radio" name="${p.pair}_${q}" value="${v}"> ${l}</label>`).join("") + "</div>";
  }
  div.innerHTML = html;
  root.appendChild(div);
  const mark = () => div.classList.toggle("done",
    Object.keys(QUESTIONS).every(q => store[`${p.pair}_${q}`]));
  for (const r of div.querySelectorAll("input[type=radio]")) {
    if (store[r.name] === r.value) r.checked = true;
    r.onchange = () => { store[r.name] = r.value; save(); mark(); };
  }
  mark();
}
document.getElementById("dl").onclick = () => {
  const name = (who.value || "").trim();
  const missing = SHEET.filter(p => Object.keys(QUESTIONS).some(q => !store[`${p.pair}_${q}`]));
  const status = document.getElementById("status");
  if (!name) { status.textContent = "Enter your name first."; return; }
  if (missing.length && !confirm(`${missing.length} pair(s) unanswered. Download anyway?`)) return;
  const rows = [["listener", "pair", ...Object.keys(QUESTIONS)]];
  for (const p of SHEET) rows.push([name, p.pair, ...Object.keys(QUESTIONS).map(q => store[`${p.pair}_${q}`] || "")]);
  const csv = rows.map(r => r.map(v => `"${String(v).replace(/"/g, '""')}"`).join(",")).join("\\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([csv + "\\n"], {type: "text/csv"}));
  a.download = `answers_${name.replace(/[^\\w-]+/g, "_")}.csv`;
  a.click();
  status.textContent = "Downloaded. Thank you!";
};
</script></body></html>
"""


# ---------------------------------------------------------------- score

def tally(key: list[dict], answers: list[dict]) -> dict:
    """Count DPO / original / no-preference choices per question, overall, per listener and per
    caption feature. answers: rows {listener, pair, match, musical} with A / B / same."""
    by_pair = {k["pair"]: k for k in key}
    result = {}
    for q in QUESTIONS:
        counts = {"dpo": 0, "original": 0, "same": 0}
        listeners = defaultdict(lambda: {"dpo": 0, "original": 0, "same": 0})
        features = defaultdict(lambda: {"dpo": 0, "original": 0, "same": 0})
        agree = total_auto = 0
        for a in answers:
            k = by_pair.get(str(a["pair"]).zfill(2))
            choice = (a.get(q) or "").strip()
            if k is None or choice not in CHOICES:
                continue
            pick = "same" if choice == "same" else ("dpo" if choice == k["dpo_side"] else "original")
            for c in (counts, listeners[a["listener"]], *(features[f] for f in k["asked"])):
                c[pick] += 1
            auto = k["reward_after"] - k["reward_before"]
            if pick != "same" and auto != 0:
                total_auto += 1
                agree += (pick == "dpo") == (auto > 0)
        decided = counts["dpo"] + counts["original"]
        result[q] = {**counts, "dpo_rate": counts["dpo"] / decided if decided else float("nan"),
                     "p_value": binom_p(counts["dpo"], decided),
                     "agree_with_reward": agree / total_auto if total_auto else float("nan"),
                     "by_listener": dict(listeners), "by_feature": dict(features)}
    auto = [k["reward_after"] - k["reward_before"] for k in key]
    result["reward"] = {"dpo_higher": sum(d > 0 for d in auto), "original_higher": sum(d < 0 for d in auto),
                        "tied": sum(d == 0 for d in auto),
                        "mean_before": sum(k["reward_before"] for k in key) / len(key),
                        "mean_after": sum(k["reward_after"] for k in key) / len(key)}
    return result


def score(args) -> dict:
    test = Path(args.test)
    with open(test / "key.json", encoding="utf-8") as f:
        key = json.load(f)["pairs"]
    answers = []
    for path in args.answers:
        with open(path, newline="", encoding="utf-8") as f:
            answers += list(csv.DictReader(f))
    res = tally(key, answers)
    listeners = sorted({a["listener"] for a in answers})
    print(f"{len(key)} pairs, {len(listeners)} listener(s): {', '.join(listeners)}\n")
    for q, text in QUESTIONS.items():
        r = res[q]
        print(f"{text}\n  DPO {r['dpo']}  original {r['original']}  no preference {r['same']}"
              f"  -> DPO preferred {r['dpo_rate']:.0%} of decided answers, p = {r['p_value']:.3f}")
        for who, c in sorted(r["by_listener"].items()):
            print(f"    {who:<16} DPO {c['dpo']:>3}  original {c['original']:>3}  same {c['same']:>3}")
        if q == "match":
            for f, c in sorted(r["by_feature"].items()):
                print(f"    {f:<16} DPO {c['dpo']:>3}  original {c['original']:>3}  same {c['same']:>3}")
            ag = r["agree_with_reward"]
            print("    listeners agreed with the automatic reward on "
                  + ("n/a (the reward tied on every pair)" if ag != ag else f"{ag:.0%}")
                  + " of answers where both had a preference")
        print()
    rw = res["reward"]
    print(f"Automatic reward on these pairs: original {rw['mean_before']:.3f}, DPO {rw['mean_after']:.3f} "
          f"(DPO higher on {rw['dpo_higher']}, original on {rw['original_higher']}, tied {rw['tied']})")
    with open(test / "results.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"\nwrote {test / 'results.json'}")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="generate, render and shuffle the A/B clips")
    p.add_argument("--before", required=True, help="original 'full' checkpoint")
    p.add_argument("--after", required=True, help="DPO checkpoint")
    p.add_argument("--pairs", type=int, default=20)
    p.add_argument("--split", default="test", help="prompts from this split (held out from DPO)")
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--guidance", type=float, default=2.0)
    p.add_argument("--tempo", type=float, default=160)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--soundfont", help="default: $SOUNDFONT")
    p.add_argument("--out", help="default: outputs/listening_test/test-<MMDD-HHMM>")
    s = sub.add_parser("score", help="score answer files against the key")
    s.add_argument("test", help="the folder prepare wrote")
    s.add_argument("answers", nargs="+", help="answers_<name>.csv files from the listening page")
    args = ap.parse_args()
    prepare(args) if args.cmd == "prepare" else score(args)


if __name__ == "__main__":
    main()
