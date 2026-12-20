"""Human feedback: rate two solos over the same changes, then fine-tune on your choices (DPO).

    # 1. rate: opens a page in your browser; each pair plays automatically, press A or B
    python -m src.feedback rate --ckpt best.pt

    # 2. train: DPO on every choice so far -> outputs/checkpoints/feedback-<time>/best.pt
    python -m src.feedback train --ckpt best.pt

    # 3. (optional) rate the new model's output, then train again from the ORIGINAL checkpoint
    #    on all choices: python -m src.feedback rate --ckpt outputs/checkpoints/feedback-.../best.pt

Rating. A background thread keeps `--buffer` pairs ready: it picks a captioned training phrase
(its chords, one of its captions, its tempo), samples a few solos with the model, keeps two
finished, different ones, and renders both over the same backing band. The page shows the
caption and the changes, plays A then B, and records your choice in data/feedback/prefs.jsonl
the moment you make it (quit any time; nothing is lost). Keys: 1 / 2 replay A / B, A or <- picks
A, B or -> picks B, S skips (can't decide / both bad), Z / X star A / B. A star marks a solo as
exceptionally good; star first, then choose (a star works with a skip too).

Real clips. About --real-rate of the pairs (default 1 in 5) put one model solo against the real
Weimar phrase whose chords and caption the prompt came from, on a random side, rendered the
same way. After you choose, the page says which one was real and keeps a running score; if you
pick the model about half the time, you can't tell them apart. These pairs train like any other:
picking the real solo teaches "more like this", picking the model's is a strong vote for it.
`python -m src.feedback stats` summarizes everything rated so far.

Settings (--vary). A and B get different generation settings: each pair changes one of the
guidance, the temperature or the phrasing (breath rule, src.generate.Phrasing; two values from
--guidance-grid / --temperature-grid / --phrasing-grid) and shares the others, with the same random seed on both sides so the setting is the main difference. The page
reveals the settings after you choose, and `stats` ranks each value by how often it wins its
head-to-heads (a Bradley-Terry strength), so you can pick the settings you like best for
generation without any training. These pairs also train like any other.

Training. Each choice is a (chosen, rejected) pair over the same chords and caption. DPO
(src.dpo.dpo_loss, the same loss as the feature-reward run) raises the chosen solo's probability
relative to a frozen copy of the starting checkpoint and lowers the rejected one's. Stars add two
things: a pair whose chosen solo is starred counts --star-weight times in the DPO loss, and every
starred solo is also imitated directly (--sft-weight x the ordinary next-token loss on it, the
same loss as training on real solos), so the model moves toward your best examples and not only
away from the worse one of each pair. A share of the rated pairs is held out (whole rows, stars
included): "held-out agreement" is how often the trained model prefers the solo you
preferred on choices it never trained on. That's the number that says whether it learned your
taste rather than memorizing pairs. Weimar validation loss is checked before and after, to catch
the model forgetting how to play.

How many choices: a few hundred is where DPO usually starts to show; 100 is a sensible first
try. At roughly 10-15 seconds a pair, 100 choices take about 20 minutes.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import queue
import random
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import torch

# The renderer starts FluidSynth subprocesses after the text tokenizer has run; without this,
# Hugging Face tokenizers prints a fork warning for every clip.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parents[1]
PREFS = ROOT / "data" / "feedback" / "prefs.jsonl"
CLIPS = ROOT / "outputs" / "feedback" / "clips"
MIN_NOTES = 4
TEMPO_RANGE = (100.0, 220.0)  # phrase tempos are clamped to this so clips are easy to judge


# ---------------------------------------------------------------- storage

def append_pref(row: dict, path: Path = PREFS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def load_prefs(path: Path = PREFS) -> list[dict]:
    if not Path(path).exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def to_pairs(prefs: list[dict], star_weight: float = 1.0) -> list[tuple[dict, dict, float]]:
    """Rated rows -> (chosen, rejected, weight) dataset items (skips dropped). A pair whose
    chosen solo is starred gets `star_weight`, the rest 1. Rows from before stars existed have
    no "starred" field and count as unstarred."""
    from src.dpo import to_item

    pairs = []
    for r in prefs:
        if r.get("choice") not in ("A", "B"):
            continue
        win, lose = (r["a"], r["b"]) if r["choice"] == "A" else (r["b"], r["a"])
        weight = star_weight if r["choice"] in r.get("starred", []) else 1.0
        pairs.append((to_item(win, r["chords"], r["caption"]),
                      to_item(lose, r["chords"], r["caption"]), weight))
    return pairs


def starred_items(prefs: list[dict]) -> list[dict]:
    """Every starred solo (whatever the choice, skips included) as a dataset item to imitate."""
    from src.dpo import to_item

    return [to_item(r["a" if s == "A" else "b"], r["chords"], r["caption"])
            for r in prefs for s in r.get("starred", [])]


def usable_rows(prefs: list[dict]) -> list[dict]:
    """Rows that carry a signal: an A/B choice, or at least one star."""
    return [r for r in prefs if r.get("choice") in ("A", "B") or r.get("starred")]


# ---------------------------------------------------------------- rating: making pairs

def default_soundfont() -> str | None:
    if os.environ.get("SOUNDFONT"):
        return os.environ["SOUNDFONT"]
    import importlib.util

    # locate the package without importing it (its import can fail on unrelated dependencies)
    spec = importlib.util.find_spec("pretty_midi")
    if spec is None or not spec.origin:
        return None
    sf = Path(spec.origin).parent / "TimGM6mb.sf2"
    return str(sf) if sf.exists() else None


def load_rating_prompts(split: str, seed: int) -> list[dict]:
    """Captioned phrases of `split`: {phrase_id, chords, caption, tempo}."""
    import yaml

    from src.data.dataset import load_captions
    from src.data.phrases import load_phrases

    with open(ROOT / "configs" / "data.yaml") as f:
        captions = load_captions(ROOT / yaml.safe_load(f)["paths"]["captions"])
    rng = random.Random(seed)
    prompts = []
    for p in load_phrases(split):
        if captions.get(p["phrase_id"]):
            tempo = float(p.get("meta", {}).get("tempo") or 160)
            prompts.append({"phrase_id": p["phrase_id"], "chords": p["chords"],
                            "caption": rng.choice(captions[p["phrase_id"]]),
                            "tempo": min(max(tempo, TEMPO_RANGE[0]), TEMPO_RANGE[1]),
                            # the real phrase itself, for real-vs-model pairs
                            "real_notes": p["notes"], "bars": p["bars"],
                            "performer": p.get("meta", {}).get("performer")})
    rng.shuffle(prompts)
    return prompts


def usable(outs: list[dict]) -> list[dict]:
    """Finished samples with enough notes to judge."""
    from src.tokens import remi

    eos = remi.vocab()[remi.EOS]
    return [o for o in outs if o["tokens"] and o["tokens"][-1] == eos
            and len(o.get("notes", [])) >= MIN_NOTES]


def real_clip(prompt: dict, max_len: int) -> dict | None:
    """The prompt's real phrase as a clip {notes, bars, chords, tokens}, or None if it can't be
    used (too few notes, or longer than the model can score)."""
    from src.tokens import remi

    phrase = {"notes": prompt["real_notes"], "bars": prompt["bars"], "chords": prompt["chords"]}
    if len(phrase["notes"]) < MIN_NOTES:
        return None
    try:
        tokens = remi.encode(phrase)
    except Exception:  # a phrase the tokenizer rejects is simply not offered
        return None
    return {**phrase, "tokens": tokens} if len(tokens) <= max_len else None


def pick_two(outs: list[dict]) -> tuple[dict, dict] | None:
    """Two finished, different samples with enough notes to judge, or None."""
    good = usable(outs)
    for i, a in enumerate(good):
        for b in good[i + 1:]:
            if a["tokens"] != b["tokens"]:
                return a, b
    return None


class PairMaker(threading.Thread):
    """Background thread that keeps a queue of rendered pairs ready."""

    def __init__(self, model, prompts: list[dict], soundfont: str, args, out: "queue.Queue"):
        super().__init__(daemon=True)
        self.model, self.prompts, self.soundfont, self.args, self.out = (
            model, prompts, soundfont, args, out)
        self.error: str | None = None
        self.deck: list[bool] = []

    def choose_settings(self, rng: random.Random) -> tuple[dict, dict, str | None]:
        """(settings for A, settings for B, the knob that differs). With --vary, exactly one of
        guidance / temperature / phrasing differs between A and B (two different values from its
        grid, on random sides) and the others are shared (random grid values), so each choice
        answers one question. A grid with one value is never varied. Without --vary both sides
        use --guidance / --temperature / --phrasing and the knob is None."""
        base = {"guidance": self.args.guidance, "temperature": self.args.temperature,
                "phrasing": getattr(self.args, "phrasing", 0.0)}
        if not getattr(self.args, "vary", False):
            return base, dict(base), None
        grids = {"guidance": self.args.guidance_grid, "temperature": self.args.temperature_grid,
                 "phrasing": getattr(self.args, "phrasing_grid", [0.0])}
        knob = rng.choice([k for k, g in grids.items() if len(g) >= 2])
        a, b = rng.sample(grids[knob], 2)
        shared = {k: rng.choice(g) for k, g in grids.items() if k != knob}
        return {**base, **shared, knob: a}, {**base, **shared, knob: b}, knob

    def next_is_real(self, rng: random.Random) -> bool:
        """Block schedule for real clips: with --real-rate 0.2, exactly one real pair in every
        block of 5, at a random position (independent coin flips can go 20 pairs without one)."""
        rate = getattr(self.args, "real_rate", 0.0)
        if rate <= 0:
            return False
        if not self.deck:
            k = max(1, round(1 / rate))
            self.deck = [True] + [False] * (k - 1)
            rng.shuffle(self.deck)
        return self.deck.pop()

    def run(self) -> None:
        from src.generate import sample_batch
        from src.render import render_phrase

        rng = random.Random(self.args.seed)
        i = 0
        try:
            while True:
                pr = self.prompts[i % len(self.prompts)]
                i += 1
                seed = rng.randrange(2**31)

                def gen(st: dict, n: int) -> list[dict]:
                    # one seed for both sides: they differ by the setting, not by luck
                    return sample_batch(self.model, [(pr["chords"], pr["caption"])], n=n,
                                        temperature=st["temperature"], top_p=self.args.top_p,
                                        guidance=st["guidance"], seed=seed,
                                        phrasing=st.get("phrasing", 0.0))[0]

                sa, sb, knob = self.choose_settings(rng)
                want_real = self.next_is_real(rng)
                real = real_clip(pr, self.model.decoder.max_len) if want_real else None
                real_side, two, settings = None, None, (sa, sb)
                if real is not None:
                    good = usable(gen(sa, self.args.samples))
                    if good:
                        # model vs the real phrase these chords came from, on a random side;
                        # nothing is varied in these pairs
                        real_side, knob = rng.choice("AB"), None
                        two = (real, good[0]) if real_side == "A" else (good[0], real)
                        settings = (None, sa) if real_side == "A" else (sa, None)
                if want_real and real_side is None:
                    self.deck.append(True)  # this prompt couldn't give one: keep the slot
                if two is None and knob is None:
                    two = pick_two(gen(sa, self.args.samples))
                elif two is None:
                    half = max(1, self.args.samples // 2)
                    ga, gb = usable(gen(sa, half)), usable(gen(sb, half))
                    two = (ga[0], gb[0]) if ga and gb else None
                if two is None:
                    continue
                pair_id = f"{time.strftime('%m%d%H%M%S')}_{i:05d}"
                backing_seed = rng.randrange(2**31)
                for letter, o in zip("AB", two):
                    render_phrase(o, CLIPS, self.soundfont, tempo=pr["tempo"],
                                  name=f"{pair_id}_{letter}", seed=backing_seed)
                prompt = {k: v for k, v in pr.items() if k not in ("real_notes", "bars")}
                self.out.put({**prompt, "id": pair_id, "a": two[0]["tokens"],
                              "b": two[1]["tokens"], "real": real_side,
                              "settings": {"A": settings[0], "B": settings[1]}, "varied": knob,
                              "n_notes": [len(two[0]["notes"]), len(two[1]["notes"])]})
        except Exception as e:  # surface it on the page instead of dying silently
            self.error = f"{type(e).__name__}: {e}"
            raise


# ---------------------------------------------------------------- rating: the page

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Solo Ratings</title>
<style>
:root{--bg:#f7f6f2;--card:#fff;--ink:#1d1d1b;--muted:#6b6a65;--line:#dedcd5;--a:#2f6fdb;--b:#d9622b;--ok:#2f8a4e}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--card:#22221f;--ink:#ecebe6;--muted:#a3a29b;--line:#3a3934;--a:#6b9bf0;--b:#f08a5a;--ok:#5cc27f}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,-apple-system,sans-serif}
main{max-width:760px;margin:0 auto;padding:24px 16px}
header{display:flex;justify-content:space-between;align-items:baseline;gap:12px;flex-wrap:wrap}
h1{font-size:20px;margin:0}.count{color:var(--muted);font-variant-numeric:tabular-nums}
.prompt{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px;margin:16px 0}
.caption{font-size:18px;margin:0 0 6px}.chords{color:var(--muted);font-family:ui-monospace,monospace;font-size:14px;overflow-wrap:anywhere}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px}@media(max-width:560px){.pair{grid-template-columns:1fr}}
.clip{background:var(--card);border:2px solid var(--line);border-radius:12px;padding:16px;text-align:center}
.clip.playing{border-color:currentColor}.clip.A{color:var(--a)}.clip.B{color:var(--b)}
.clip h2{margin:0 0 10px;font-size:28px}.clip audio{width:100%}
button{font:inherit;border-radius:10px;border:1px solid var(--line);background:var(--card);color:var(--ink);padding:10px 14px;cursor:pointer}
.pick{width:100%;margin-top:10px;font-weight:600;color:#fff;border:0}.A .pick{background:var(--a)}.B .pick{background:var(--b)}
.star{margin-top:8px;width:100%;color:var(--muted)}.star.on{color:#fff;background:#c99a06;border-color:#c99a06}
.row{display:flex;gap:10px;justify-content:center;margin-top:14px;flex-wrap:wrap}
.keys{color:var(--muted);font-size:14px;text-align:center;margin-top:14px}
kbd{border:1px solid var(--line);border-bottom-width:2px;border-radius:5px;padding:0 6px;font-size:13px}
#reveal{text-align:center;margin:14px auto 0;padding:10px 14px;border-radius:10px;max-width:560px;border:1px solid var(--line);background:var(--card)}
#reveal.real{border-color:#c99a06}#reveal b{font-weight:650}
#status{text-align:center;color:var(--muted);min-height:24px;margin-top:10px}#status.ok{color:var(--ok)}
#start{display:block;margin:40px auto;font-size:18px;padding:14px 28px}
</style></head><body><main>
<header><h1>Which solo do you like better?</h1><span class="count" id="count"></span></header>
<button id="start">Start rating</button>
<div id="ui" hidden>
  <div class="prompt"><p class="caption" id="caption"></p><div class="chords" id="chords"></div></div>
  <div class="pair">
    <div class="clip A" id="clipA"><h2>A</h2><audio id="audA" controls preload="auto"></audio><button class="pick" data-c="A">A is better</button><button class="star" data-s="A">☆ Star A</button></div>
    <div class="clip B" id="clipB"><h2>B</h2><audio id="audB" controls preload="auto"></audio><button class="pick" data-c="B">B is better</button><button class="star" data-s="B">☆ Star B</button></div>
  </div>
  <div class="row"><button data-c="skip">Skip / can't decide</button>
    <label><input type="checkbox" id="auto" checked> play A then B automatically</label></div>
  <p class="keys"><kbd>1</kbd>/<kbd>2</kbd> replay A/B · <kbd>A</kbd> or <kbd>←</kbd> A better · <kbd>B</kbd> or <kbd>→</kbd> B better · <kbd>S</kbd> skip<br><kbd>Z</kbd>/<kbd>X</kbd> star A/B (exceptionally good; star first, then choose)</p>
</div>
<p id="reveal" hidden></p><p id="status"></p>
</main><script>
const $=id=>document.getElementById(id);let cur=null,busy=false,stars=new Set();
function drawStars(){document.querySelectorAll('[data-s]').forEach(b=>{const on=stars.has(b.dataset.s);
  b.classList.toggle('on',on);b.textContent=(on?'★ Starred ':'☆ Star ')+b.dataset.s})}
function star(x){if(!cur)return;stars.has(x)?stars.delete(x):stars.add(x);drawStars()}
function auto(){try{return localStorage.getItem('auto')!=='0'}catch(e){return true}}
$('auto').checked=auto();$('auto').onchange=e=>{try{localStorage.setItem('auto',e.target.checked?'1':'0')}catch(_){}};
function mark(){$('clipA').classList.toggle('playing',!$('audA').paused);$('clipB').classList.toggle('playing',!$('audB').paused)}
for(const id of['audA','audB'])for(const ev of['play','pause','ended'])$(id).addEventListener(ev,mark);
$('audA').addEventListener('ended',()=>{if($('auto').checked&&cur&&!cur.bPlayed){cur.bPlayed=true;$('audB').play()}});
function play(x){const o=x==='A'?$('audB'):$('audA');o.pause();const a=x==='A'?$('audA'):$('audB');a.currentTime=0;a.play()}
async function next(){busy=true;$('status').className='';$('status').textContent='Getting the next pair…';
  const r=await fetch('next');const d=await r.json();
  if(d.error){$('status').textContent='Generator stopped: '+d.error;return}
  cur=d;stars=new Set();drawStars();$('caption').textContent='“'+d.caption+'”';$('chords').textContent=d.chords+'  ·  '+Math.round(d.tempo)+' bpm';
  $('audA').src='clips/'+d.id+'_A.wav';$('audB').src='clips/'+d.id+'_B.wav';$('count').textContent=d.rated+' rated · '+d.starred+' starred';
  $('status').textContent='';busy=false;if($('auto').checked)play('A')}
async function choose(c){if(busy||!cur)return;busy=true;$('audA').pause();$('audB').pause();
  const r=await fetch('choice',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({id:cur.id,choice:c,starred:[...stars].sort()})});
  const d=await r.json();$('count').textContent=d.rated+' rated · '+d.starred+' starred';$('status').className='ok';
  const st=stars.size?' (starred '+[...stars].sort().join(' and ')+')':'';
  const rv=$('reveal');rv.hidden=false;
  if(d.real){const fooled=c!=='skip'&&c!==d.real;rv.className='real';
    rv.innerHTML='<b>'+d.real+' was the real solo</b>'+(d.performer?' ('+d.performer+')':'')+'. '+
      (c==='skip'?'You skipped.':fooled?'You picked the model.':'You picked the real one.')+
      '<br>Real vs model so far: you picked the model in <b>'+d.real_fooled+' of '+d.real_seen+'</b>.'}
  else{rv.className='';rv.textContent='Both solos were generated by the model.'}
  if(d.varied&&d.settings){const f=x=>'guidance '+x.guidance+', temperature '+x.temperature+', phrasing '+(x.phrasing||0),
      w=c==='skip'?'':' You picked the one with '+d.varied+' '+d.settings[c][d.varied]+'.';
    rv.innerHTML+='<br>A: '+f(d.settings.A)+' · B: '+f(d.settings.B)+'.'+w}
  $('status').textContent=(c==='skip'?'Skipped':'Saved: '+c+' is better')+st;cur=null;next()}
document.querySelectorAll('[data-c]').forEach(b=>b.onclick=()=>choose(b.dataset.c));
document.querySelectorAll('[data-s]').forEach(b=>b.onclick=()=>star(b.dataset.s));
$('start').onclick=()=>{$('start').hidden=true;$('ui').hidden=false;next()};
document.addEventListener('keydown',e=>{if(e.target.tagName==='INPUT'||e.metaKey||e.ctrlKey)return;const k=e.key.toLowerCase();
  if(!$('ui').hidden){if(k==='1')play('A');else if(k==='2')play('B');else if(k==='a'||k==='arrowleft')choose('A');
  else if(k==='b'||k==='arrowright')choose('B');else if(k==='s')choose('skip');else if(k==='z')star('A');else if(k==='x')star('B');else return;e.preventDefault()}
  else if(k==='enter'||k===' '){$('start').click();e.preventDefault()}});
</script></body></html>"""


def chords_text(chords: list[str]) -> str:
    from src.eval.blind_test import chords_text as _ct
    return _ct(chords)


def serve(ready: "queue.Queue", maker: PairMaker, ckpt: str, port: int,
          prefs_path: Path = PREFS) -> None:
    pending: dict[str, dict] = {}
    lock = threading.Lock()
    existing = load_prefs(prefs_path)
    rated = [sum(r.get("choice") in ("A", "B") for r in existing)]
    starred = [sum(len(r.get("starred", [])) for r in existing)]
    real_rows = [r for r in existing if r.get("real") and r.get("choice") in ("A", "B")]
    real_seen = [len(real_rows)]
    real_fooled = [sum(r["choice"] != r["real"] for r in real_rows)]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):  # keep the terminal quiet
            pass

        def _send(self, body: bytes, ctype: str, code: int = 200):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200):
            self._send(json.dumps(obj).encode(), "application/json", code)

        def do_GET(self):
            path = unquote(self.path.split("?")[0])
            if path in ("/", "/index.html"):
                return self._send(PAGE.encode(), "text/html; charset=utf-8")
            if path == "/next":
                while True:
                    try:
                        item = ready.get(timeout=1.0)
                        break
                    except queue.Empty:
                        if maker.error or not maker.is_alive():
                            return self._json({"error": maker.error or "generator stopped"})
                with lock:
                    pending[item["id"]] = item
                return self._json({"id": item["id"], "caption": item["caption"],
                                   "chords": chords_text(item["chords"]), "tempo": item["tempo"],
                                   "rated": rated[0], "starred": starred[0]})
            if path.startswith("/clips/"):
                f = CLIPS / Path(path).name
                if f.suffix == ".wav" and f.exists():
                    return self._send(f.read_bytes(), "audio/wav")
            self._send(b"not found", "text/plain", 404)

        def do_POST(self):
            if self.path != "/choice":
                return self._send(b"not found", "text/plain", 404)
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            with lock:
                item = pending.pop(body.get("id"), None)
            stars = body.get("starred") or []
            if (item is None or body.get("choice") not in ("A", "B", "skip")
                    or not set(stars) <= {"A", "B"}):
                return self._json({"error": "unknown pair, choice or star", "rated": rated[0],
                                   "starred": starred[0]}, 400)
            append_pref({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "id": item["id"],
                         "ckpt": ckpt, "phrase_id": item["phrase_id"], "chords": item["chords"],
                         "caption": item["caption"], "tempo": item["tempo"],
                         "a": item["a"], "b": item["b"], "choice": body["choice"],
                         "starred": sorted(set(stars)), "real": item.get("real"),
                         "settings": item.get("settings"), "varied": item.get("varied")},
                        prefs_path)
            if body["choice"] != "skip":
                rated[0] += 1
                if item.get("real"):
                    real_seen[0] += 1
                    real_fooled[0] += body["choice"] != item["real"]
            starred[0] += len(set(stars))
            self._json({"rated": rated[0], "starred": starred[0], "real": item.get("real"),
                        "performer": item.get("performer") if item.get("real") else None,
                        "real_seen": real_seen[0], "real_fooled": real_fooled[0],
                        "settings": item.get("settings"), "varied": item.get("varied")})

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://localhost:{port}/"
    print(f"rating page: {url}   (choices -> {prefs_path}; Ctrl+C to stop)")
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print(f"\nstopped; {rated[0]} choices in {prefs_path}")


def resolve_ckpt(ckpt: str, root: Path = ROOT) -> str:
    """'latest' -> the newest feedback run's best.pt (by folder time); anything else unchanged."""
    if ckpt != "latest":
        return ckpt
    runs = sorted((root / "outputs" / "checkpoints").glob("feedback-*/best.pt"),
                  key=lambda f: f.stat().st_mtime)
    if not runs:
        raise SystemExit("--ckpt latest: no feedback runs in outputs/checkpoints/ yet")
    found = str(runs[-1].relative_to(root))
    print(f"--ckpt latest -> {found}")
    return found


def cmd_rate(args) -> None:
    from src.generate import load_model

    args.ckpt = resolve_ckpt(args.ckpt)

    soundfont = args.soundfont or default_soundfont()
    if not soundfont:
        raise SystemExit("no soundfont: pass --soundfont or set $SOUNDFONT")
    model = load_model(ROOT / args.ckpt, "cuda" if torch.cuda.is_available() else "cpu")
    if model.conditioning != "full":
        raise SystemExit(f"{args.ckpt} is a '{model.conditioning}' model: it takes no caption")
    prompts = load_rating_prompts(args.split, args.seed)
    print(f"{len(prompts)} captioned {args.split} phrases; preparing the first pairs…")
    ready: queue.Queue = queue.Queue(maxsize=args.buffer)
    maker = PairMaker(model, prompts, soundfont, args, ready)
    maker.start()
    serve(ready, maker, str(args.ckpt), args.port)


# ---------------------------------------------------------------- training

def split_pairs(pairs: list, holdout: float, seed: int) -> tuple[list, list]:
    """Shuffle and hold out a share of the pairs (at least 1 when there are 5 or more)."""
    pairs = pairs[:]
    random.Random(seed).shuffle(pairs)
    n_held = int(round(len(pairs) * holdout))
    if holdout > 0 and n_held == 0 and len(pairs) >= 5:
        n_held = 1
    return pairs[n_held:], pairs[:n_held]


@torch.no_grad()
def agreement(model, ref, pairs: list, beta: float, device, bs: int = 16) -> dict:
    """On `pairs`: DPO loss, and how often the model prefers your choice (margin > 0)."""
    from src.dpo import dpo_loss, pair_logprobs

    if not pairs:
        return {"loss": float("nan"), "agreement": float("nan"), "margin": float("nan")}
    losses, margins = [], []
    for i in range(0, len(pairs), bs):
        chunk = pairs[i:i + bs]
        chosen, rejected = [p[0] for p in chunk], [p[1] for p in chunk]
        pi_w, pi_l = pair_logprobs(model, chosen, rejected, device)
        ref_w, ref_l = pair_logprobs(ref, chosen, rejected, device)
        loss, margin = dpo_loss(pi_w, pi_l, ref_w, ref_l, beta)
        losses.append(loss.item() * len(chunk))
        margins.append(margin)
    margins = torch.cat(margins)
    return {"loss": sum(losses) / len(pairs), "agreement": (margins > 0).float().mean().item(),
            "margin": margins.mean().item()}


@torch.no_grad()
def imitation_nll(model, items: list[dict], device, bs: int = 16) -> float:
    """Mean per-token negative log-likelihood of `items` (lower = more likely to play them)."""
    if not items:
        return float("nan")
    total = tokens = 0.0
    for i in range(0, len(items), bs):
        nll, n = _nll(model, items[i:i + bs], device)
        total += nll.item() * n
        tokens += n
    return total / tokens


def _nll(model, items: list[dict], device) -> tuple[torch.Tensor, int]:
    """(mean per-token NLL, token count) of items, with gradients."""
    from src.data.dataset import collate
    from src.dpo import seq_logprob
    from src.tokens import remi

    batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in collate(items).items()}
    n = int(batch["ids"][:, 1:].ne(remi.pad_id()).sum())
    return -seq_logprob(model, batch).sum() / n, n


def flat_metrics(row: dict) -> dict:
    """One history row -> W&B metric names (only the values that exist)."""
    out = {}
    for part in ("train", "held"):
        for k, v in (row.get(part) or {}).items():
            if v == v:  # skip NaN (nothing held out)
                out[f"feedback/{part}_{k}"] = v
    if row.get("starred_nll") is not None:
        out["feedback/starred_nll"] = row["starred_nll"]
    if row.get("weimar_val_loss") is not None:
        out["eval/weimar_val_loss"] = row["weimar_val_loss"]
    if "epoch" in row:
        out["epoch"] = row["epoch"]
    return out


def train_dpo(model, pairs: list, held: list, args, device, val_loss=None,
              starred: list | None = None, log=None) -> tuple[dict, list]:
    """DPO on (chosen, rejected, weight) pairs against a frozen copy of `model`, plus, when
    there are starred solos, an imitation term: args.sft_weight x their per-token NLL (the
    ordinary training loss), one batch of starred solos per DPO batch. Returns (best state
    dict, per-epoch history). The best epoch is the one with the lowest held-out DPO loss
    (the last epoch when nothing is held out). log(metrics, step), if given, gets the DPO loss
    every step and the full metrics every epoch (W&B)."""
    from src.dpo import dpo_loss, pair_logprobs

    starred = list(starred or [])
    step = 0
    sft_weight = getattr(args, "sft_weight", 0.0)

    ref = copy.deepcopy(model).eval().requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    rng = random.Random(args.seed)
    history, best_state, best_key = [], copy.deepcopy(model.state_dict()), float("inf")
    model.eval()  # no dropout: policy and reference are compared like for like (as in src.dpo)
    bs = args.batch_size
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(pairs)
        rng.shuffle(starred)
        n_batches = max(-(-len(pairs) // bs), -(-len(starred) // bs) if sft_weight else 0)
        for b in range(n_batches):
            loss = torch.zeros((), device=device)
            chunk = pairs[b * bs:(b + 1) * bs]
            if chunk:
                chosen, rejected = [p[0] for p in chunk], [p[1] for p in chunk]
                w = torch.tensor([p[2] for p in chunk], device=device)
                pi_w, pi_l = pair_logprobs(model, chosen, rejected, device)
                with torch.no_grad():
                    ref_w, ref_l = pair_logprobs(ref, chosen, rejected, device)
                _, margin = dpo_loss(pi_w, pi_l, ref_w, ref_l, args.beta)
                # weighted DPO loss: starred winners count star_weight times
                loss = loss + (-torch.nn.functional.logsigmoid(args.beta * margin) * w).sum() / w.sum()
            if starred and sft_weight:
                # cycle through the starred solos, one batch per step
                k = (b * bs) % len(starred)
                items = (starred + starred)[k:k + min(bs, len(starred))]
                loss = loss + sft_weight * _nll(model, items, device)[0]
            opt.zero_grad()
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
            opt.step()
            step += 1
            if log:
                m = {"feedback/loss": loss.item(), "train/grad_norm": gnorm, "epoch": epoch}
                if chunk:
                    m["feedback/batch_margin"] = margin.mean().item()
                log(m, step)
        row = {"epoch": epoch, "train": agreement(model, ref, pairs, args.beta, device),
               "held": agreement(model, ref, held, args.beta, device)}
        if starred:
            row["starred_nll"] = imitation_nll(model, starred, device)
        if val_loss is not None:
            row["weimar_val_loss"] = val_loss(model)
        history.append(row)
        if log:
            log(flat_metrics(row), step)
        print(f"epoch {epoch}: train agreement {row['train']['agreement']:.0%} "
              f"(loss {row['train']['loss']:.3f}) | held-out agreement "
              f"{row['held']['agreement']:.0%} (loss {row['held']['loss']:.3f})"
              + (f" | starred NLL {row['starred_nll']:.3f}" if starred else "")
              + (f" | Weimar val loss {row['weimar_val_loss']:.3f}" if val_loss else ""))
        key = row["held"]["loss"] if held else -epoch
        if key < best_key:
            best_key, best_state = key, copy.deepcopy(model.state_dict())
    return best_state, history


def cmd_train(args) -> None:
    from torch.utils.data import DataLoader

    from src.data.dataset import PhraseDataset, collate, load_captions
    from src.data.phrases import load_phrases
    from src.generate import load_model
    from src.train import evaluate

    args.ckpt = resolve_ckpt(args.ckpt)
    prefs = load_prefs(Path(args.prefs))
    rows = usable_rows(prefs)
    n_pairs = len(to_pairs(rows))
    if n_pairs < args.min_pairs:
        raise SystemExit(f"{n_pairs} A/B choices in {args.prefs}; rate at least "
                         f"{args.min_pairs} first (or pass --min-pairs)")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = torch.load(ROOT / args.ckpt, map_location="cpu", weights_only=False)
    model = load_model(ROOT / args.ckpt, device)
    # hold out whole rated rows, so a held-out pair's starred solo is never imitated either
    train_rows, held_rows = split_pairs(rows, args.holdout, args.seed)
    train_pairs, held = to_pairs(train_rows, args.star_weight), to_pairs(held_rows)
    starred = starred_items(train_rows)
    print(f"{n_pairs} choices, {sum(len(r.get('starred', [])) for r in rows)} stars "
          f"({len(prefs) - len(rows)} rows with neither ignored): {len(train_pairs)} pairs and "
          f"{len(starred)} starred solos to train on, {len(held)} pairs held out")
    if starred:
        print(f"starred NLL before: {imitation_nll(model, starred, device):.3f}")

    val_loss = None
    if args.val_phrases:
        import yaml
        with open(ROOT / "configs" / "data.yaml") as f:
            caps = load_captions(ROOT / yaml.safe_load(f)["paths"]["captions"])
        phrases = load_phrases("val")[:args.val_phrases]
        caps = {p["phrase_id"]: caps.get(p["phrase_id"]) or [""] for p in phrases}
        loader = DataLoader(PhraseDataset(phrases, base["model_cfg"]["max_len"] + 1, captions=caps,
                                          random_caption=False), 32, collate_fn=collate)

        def val_loss(m):
            v = evaluate(m, loader, device)
            m.eval()  # evaluate() switches back to train mode
            return v

    # where the run starts (policy == reference, so agreement isn't meaningful yet)
    before = {"epoch": 0, "held": {"loss": float(torch.log(torch.tensor(2.0)))} if held else {}}
    if starred:
        before["starred_nll"] = imitation_nll(model, starred, device)
    if val_loss:
        before["weimar_val_loss"] = val_loss(model)
        print(f"Weimar val loss before: {before['weimar_val_loss']:.3f}")

    out = ROOT / args.checkpoint_dir / f"feedback-{time.strftime('%m%d-%H%M')}"
    settings = {k: v for k, v in vars(args).items() if k != "func"}
    logger = make_logger(out.name, settings, base, enabled=not args.no_wandb)
    logger.log(flat_metrics(before), 0)
    logger.summary(n_pairs=n_pairs, n_train_pairs=len(train_pairs), n_held=len(held),
                   n_starred=len(starred))
    state, history = train_dpo(model, train_pairs, held, args, device, val_loss, starred,
                               log=logger.log)
    history.insert(0, before)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"model": state, "model_cfg": base["model_cfg"],
                "train_cfg": {**base["train_cfg"], "feedback": settings},
                "conditioning": base.get("conditioning", "full"), "init_from": str(args.ckpt),
                "n_pairs": n_pairs, "n_starred": len(starred), "history": history},
               out / "best.pt")
    (out / "history.json").write_text(json.dumps({"settings": settings, "history": history},
                                                 indent=1))
    new = out / "best.pt"
    shown = new.relative_to(ROOT) if new.is_relative_to(ROOT) else new
    last = history[-1]
    logger.summary(final_held_agreement=last["held"].get("agreement"),
                   final_weimar_val_loss=last.get("weimar_val_loss"), checkpoint=str(new))
    logger.finish()
    print(f"-> {new}\nCompare it with the original by ear:\n"
          f"  python -m src.eval.blind_test prepare --before {args.ckpt} --after {shown} --pairs 20")


# ---------------------------------------------------------------- W&B

WANDB_ENTITY = "jmsleelayuvat-occidental-college"   # the team project the other runs are in


def make_logger(run_name: str, settings: dict, base: dict, enabled: bool = True):
    """src.train.Logger for a feedback run: the team's jazz-solo-gen project (settings'
    wandb_entity, default WANDB_ENTITY), job type 'feedback', grouped with the 'full' models."""
    from src.train import Logger

    cfg = {**settings, "conditioning": base.get("conditioning", "full"), "data": "feedback",
           "job_type": "feedback", "init_from": settings.get("ckpt"),
           "wandb_entity": settings.get("wandb_entity") or WANDB_ENTITY}
    return Logger(cfg, base.get("model_cfg", {}), run_name, enabled)


def cmd_upload(args) -> None:
    """Log a finished run's history.json to W&B (for runs made before logging existed)."""
    run_dir = Path(args.run_dir)
    hist = json.loads((run_dir / "history.json").read_text())
    base = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    logger = make_logger(run_dir.name, hist["settings"], base)
    rows = hist["history"]
    if args.before and rows and rows[0].get("epoch") != 0:
        rows = [json.loads(args.before)] + rows
    for row in rows:
        logger.log(flat_metrics(row), row.get("epoch", 0))
    logger.summary(n_pairs=base.get("n_pairs"), n_starred=base.get("n_starred"),
                   final_held_agreement=rows[-1].get("held", {}).get("agreement"),
                   final_weimar_val_loss=rows[-1].get("weimar_val_loss"), uploaded=True)
    url = logger.run.url if logger.run else None
    logger.finish()
    print(f"uploaded {len(rows)} epochs of {run_dir.name}" + (f": {url}" if url else ""))


# ---------------------------------------------------------------- stats

def summarize(prefs: list[dict]) -> dict:
    """Counts, A/B side bias, and the real-vs-model test, each with an exact two-sided
    binomial p-value (how likely a split at least this lopsided is by chance)."""
    from src.eval.blind_test import binom_p

    chosen = [r for r in prefs if r.get("choice") in ("A", "B")]
    model_pairs = [r for r in chosen if not r.get("real")]
    real_pairs = [r for r in chosen if r.get("real")]
    a = sum(r["choice"] == "A" for r in model_pairs)
    fooled = sum(r["choice"] != r["real"] for r in real_pairs)
    return {"rows": len(prefs), "choices": len(chosen),
            "skips": sum(r.get("choice") == "skip" for r in prefs),
            "stars": sum(len(r.get("starred", [])) for r in prefs),
            "side_a": a, "side_n": len(model_pairs), "side_p": binom_p(a, len(model_pairs)),
            "real_fooled": fooled, "real_n": len(real_pairs),
            "real_p": binom_p(fooled, len(real_pairs)),
            "real_stars": sum(r["real"] in r.get("starred", []) for r in real_pairs),
            "model_stars_vs_real": sum(any(s != r["real"] for s in r.get("starred", []))
                                       for r in real_pairs)}


def bradley_terry(matches: list[tuple], iters: int = 500) -> dict:
    """Strength per item from (winner, loser) matches (Bradley-Terry, MM updates). Each item
    also gets one virtual win and one virtual loss against a reference of strength 1, which
    keeps strengths finite with few matches. Returned relative to the reference: 1 = even,
    2 = wins about 2:1 against an average opponent."""
    items = sorted({x for m in matches for x in m})
    p = {x: 1.0 for x in items}
    for _ in range(iters):
        new = {}
        for x in items:
            wins = sum(w == x for w, _ in matches) + 1.0
            denom = 2.0 / (p[x] + 1.0)  # the virtual win and loss
            for w, l in matches:
                if x in (w, l):
                    other = l if w == x else w
                    denom += 1.0 / (p[x] + p[other])
            new[x] = wins / denom
        p = new
    return p


def settings_table(prefs: list[dict]) -> dict:
    """Per varied knob: {value: {"n": comparisons, "wins", "strength"}}, from rated pairs whose
    two sides differed in that knob."""
    out = {}
    for knob in ("guidance", "temperature", "phrasing"):
        matches = []
        for r in prefs:
            if r.get("varied") == knob and r.get("choice") in ("A", "B"):
                win, lose = ("A", "B") if r["choice"] == "A" else ("B", "A")
                matches.append((r["settings"][win][knob], r["settings"][lose][knob]))
        if not matches:
            continue
        strength = bradley_terry(matches)
        out[knob] = {v: {"n": sum(v in m for m in matches),
                         "wins": sum(w == v for w, _ in matches), "strength": strength[v]}
                     for v in sorted(strength)}
    return out


def cmd_stats(args) -> None:
    st = summarize(load_prefs(Path(args.prefs)))
    print(f"{st['rows']} rated rows: {st['choices']} A/B choices, {st['skips']} skips, "
          f"{st['stars']} stars")
    if st["side_n"]:
        print(f"model vs model: picked A {st['side_a']} of {st['side_n']} "
              f"({st['side_a'] / st['side_n']:.0%}; p = {st['side_p']:.2f}, "
              f"p < 0.05 would suggest a side bias)")
    if st["real_n"]:
        print(f"model vs real:  picked the model {st['real_fooled']} of {st['real_n']} "
              f"({st['real_fooled'] / st['real_n']:.0%}; 50% = can't tell them apart; "
              f"p = {st['real_p']:.2f} against 50%)")
        print(f"                stars on the real solo {st['real_stars']}, "
              f"on the model's {st['model_stars_vs_real']}")
    else:
        print("model vs real:  none rated yet (rate with --real-rate > 0)")
    table = settings_table(load_prefs(Path(args.prefs)))
    if not table:
        print("settings:       none varied yet (rate with --vary)")
    for knob, rows in table.items():
        n = sum(r["n"] for r in rows.values()) // 2
        print(f"\n{knob} ({n} head-to-head choices; strength 1 = average, higher = preferred):")
        for v, r in rows.items():
            bar = "#" * round(10 * r["strength"])
            print(f"  {v:>5}: won {r['wins']:>3} of {r['n']:>3}  strength {r['strength']:.2f}  {bar}")
        best = max(rows, key=lambda v: rows[v]["strength"])
        note = " (few choices yet: treat as a hint)" if n < 30 else ""
        print(f"  -> you prefer {knob} {best}{note}")


# ---------------------------------------------------------------- CLI

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("rate", help="rate pairs of solos in the browser")
    r.add_argument("--ckpt", required=True, help="a 'full' checkpoint to generate with, or 'latest' (newest feedback run)")
    r.add_argument("--split", default="train", help="phrases whose chords and captions are used")
    r.add_argument("--samples", type=int, default=4, help="samples per prompt (two are kept)")
    r.add_argument("--temperature", type=float, default=0.9)
    r.add_argument("--top-p", type=float, default=0.9)
    r.add_argument("--guidance", type=float, default=2.0)
    r.add_argument("--buffer", type=int, default=3, help="pairs kept ready ahead of you")
    r.add_argument("--vary", action="store_true",
                   help="give A and B different settings: one of guidance / temperature / phrasing differs "
                        "per pair (see `stats` for which values win)")
    r.add_argument("--guidance-grid", type=float, nargs="+", default=[1.0, 1.5, 2.0, 2.5, 3.0])
    r.add_argument("--temperature-grid", type=float, nargs="+", default=[0.8, 0.9, 1.0])
    r.add_argument("--phrasing", type=float, default=0.0,
                   help="breath rule strength without --vary (0 = off, the model as trained)")
    r.add_argument("--phrasing-grid", type=float, nargs="+", default=[0.0, 1.0, 2.0],
                   help="with --vary (one value = never varied)")
    r.add_argument("--real-rate", type=float, default=0.2,
                   help="share of pairs that put the model against the real phrase: 0.2 = one "
                        "in every 5, at a random position; 0 = never")
    r.add_argument("--soundfont", help="default: $SOUNDFONT, else pretty_midi's General MIDI font")
    r.add_argument("--port", type=int, default=8765)
    r.add_argument("--seed", type=int, default=int(time.time()) % 100_000)
    r.set_defaults(func=cmd_rate)

    t = sub.add_parser("train", help="DPO on your choices")
    t.add_argument("--ckpt", required=True, help="starting checkpoint (and frozen reference), or 'latest' (newest feedback run)")
    t.add_argument("--prefs", default=str(PREFS))
    t.add_argument("--min-pairs", type=int, default=30)
    t.add_argument("--holdout", type=float, default=0.15, help="share of choices held out")
    t.add_argument("--epochs", type=int, default=4)
    t.add_argument("--batch-size", type=int, default=8)
    t.add_argument("--lr", type=float, default=1e-5)
    t.add_argument("--beta", type=float, default=0.1)
    t.add_argument("--star-weight", type=float, default=2.0,
                   help="DPO weight of a pair whose chosen solo is starred")
    t.add_argument("--sft-weight", type=float, default=0.5,
                   help="weight of the imitation loss on starred solos (0 = off)")
    t.add_argument("--val-phrases", type=int, default=500,
                   help="Weimar val phrases for the forgetting check (0 = skip)")
    t.add_argument("--checkpoint-dir", default="outputs/checkpoints")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--no-wandb", action="store_true", help="don't log to Weights & Biases")
    t.add_argument("--wandb-entity", default=WANDB_ENTITY, help="W&B team or user to log to")
    t.set_defaults(func=cmd_train)

    u = sub.add_parser("upload", help="log a finished run's history.json to W&B")
    u.add_argument("run_dir", help="outputs/checkpoints/feedback-<time>")
    u.add_argument("--before", help="JSON of the epoch-0 metrics, if history.json lacks them")
    u.set_defaults(func=cmd_upload)

    st = sub.add_parser("stats", help="summarize the ratings so far")
    st.add_argument("--prefs", default=str(PREFS))
    st.set_defaults(func=cmd_stats)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
