"""Live demo: an endless solo over a looping chord progression, steered by text while it plays.

    python -m src.demo --ckpt best.pt          # opens http://127.0.0.1:8770

The page asks for the next 2-bar section shortly before the current one runs out. The server
continues the line with a sliding window: the last 2 bars that were played become the start of
a 4-bar phrase (sample_batch(prefix=...)), the model writes bars 3-4, and those are the new
section. The training phrases were cut with a 2-bar stride, so "the first 2 bars are given,
write the next 2" is the situation the model was trained on. Each section is generated with
whatever text, chords and settings are on the page at that moment, so a change is heard one
or two sections later. render.chunk_score adds bass, piano and drums for just that section
(no count-in, no ending), and the browser schedules the sections back to back.

On a laptop CPU a section takes 0.2-1.7 s to generate (the dense captions are the slow ones),
well inside the 3 s a 2-bar section lasts at 160 bpm.
"""
from __future__ import annotations

import argparse
import json
import random
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "demo"
SECTION_BARS = 2
BEATS = 4
TICKS_PER_BAR = 48
SECTION_BEATS = SECTION_BARS * BEATS
SECTION_TICKS = SECTION_BARS * TICKS_PER_BAR
KEEP_FILES = 16

PRESETS = {
    "12-bar blues in F": "F7 | Bb7 | F7 | F7 | Bb7 | Bb7 | F7 | D7 | Gm7 | C7 | F7 D7 | Gm7 C7",
    "ii-V-I in C": "Dm7 | G7 | Cmaj7 | Cmaj7",
    "Minor ii-V-i in C": "Dm7b5 | G7b9 | Cm7 | Cm7",
    "Rhythm changes, A section (Bb)":
        "Bbmaj7 G7 | Cm7 F7 | Bbmaj7 G7 | Cm7 F7 | Fm7 Bb7 | Ebmaj7 Ab7 | Dm7 G7 | Cm7 F7",
    "ii-V chain down in whole steps": "Dm7 G7 | Cmaj7 | Cm7 F7 | Bbmaj7 | Bbm7 Eb7 | Abmaj7 | "
                                      "Abm7 Db7 | Gbmaj7",
    "Modal vamp (D dorian)": "Dm7 | Dm7 | Dm7 | Dm7",
}
WORDS = ["sparse", "dense", "down low", "up high", "ascending", "descending", "chromatic",
         "triplets", "sixteenth-note runs", "bluesy", "outside"]


def progression(changes: str) -> list[str]:
    """'Dm7 G7 | Cmaj7' -> one chord symbol per beat; ValueError for anything unreadable."""
    from src.data.chords import parse
    from src.generate import parse_changes

    if not changes.strip().strip("|").strip():
        raise ValueError("no chords given")
    beats = parse_changes(changes)
    if not beats or len(beats) % BEATS:
        raise ValueError("the changes must fill whole bars")
    for sym in set(beats):
        parse(sym)
    return beats


class Streamer:
    """The performance so far: what was just played, and where we are in the progression."""

    def __init__(self, model, soundfont: str | None, out_dir: Path = OUT, seed: int | None = None,
                 render: bool = True):
        self.model, self.soundfont, self.out_dir = model, soundfont, Path(out_dir)
        self.rng = random.Random(seed)
        self.render = render
        self.lock = threading.Lock()
        self.session = 0
        self.reset()

    def reset(self) -> None:
        self.played = None          # (notes, chords) of the last section, ticks from its start
        self.beat = 0               # position in the progression (beats)
        self.changes = None
        self.index = 0
        self.session += 1

    def next_section(self, s: dict) -> dict:
        from src.generate import continuation_prefix, sample_batch
        from src.render import render_chunk

        prog = progression(s.get("chords", ""))
        tempo = float(min(max(float(s.get("tempo", 160)), 60), 300))
        text = str(s.get("text", "")).strip()
        with self.lock:
            if s.get("chords") != self.changes:     # new changes: start them from the top
                self.changes, self.beat = s.get("chords"), 0
            at = lambda k: prog[(self.beat + k) % len(prog)]
            ahead = [at(k) for k in range(SECTION_BEATS)]
            following = at(SECTION_BEATS)           # the bass walks into it
            if self.played is None:                 # first section: a fresh 4-bar phrase
                window, prefix, off = ahead + [at(SECTION_BEATS + k) for k in
                                               range(SECTION_BEATS)], None, 0
            else:                                   # continue from what was just played
                notes, chords = self.played
                window, prefix, off = chords + ahead, continuation_prefix(notes, SECTION_BARS), \
                    SECTION_TICKS
            t0 = time.time()
            phrase = sample_batch(self.model, [(window, text)], n=1,
                                  temperature=float(s.get("temperature", 0.9)), top_p=0.9,
                                  guidance=float(s.get("guidance", 2.0)),
                                  phrasing=float(s.get("phrasing", 1.0)),
                                  seed=self.rng.randrange(2**31), prefix=prefix)[0][0]
            gen_ms = round(1000 * (time.time() - t0))
            notes = [{**n, "onset": n["onset"] - off} for n in phrase["notes"]
                     if off <= n["onset"] < off + SECTION_TICKS]
            bar = self.beat // BEATS
            self.played = (notes, ahead)
            self.beat = (self.beat + SECTION_BEATS) % len(prog)
            self.index += 1
            name = f"s{self.session}_{self.index:04d}.wav"
            url = None
            if self.render:
                render_chunk(notes, ahead, tempo, self.soundfont, self.out_dir / name,
                             next_chord=following, seed=self.rng.randrange(2**31))
                url = f"/sections/{name}"
                self._clean()
        return {"url": url, "index": self.index, "text": text, "tempo": tempo,
                "seconds": SECTION_BEATS * 60 / tempo, "notes": len(notes), "gen_ms": gen_ms,
                "bars": f"{bar + 1}-{bar + SECTION_BARS} of {len(prog) // BEATS}",
                "chords": " | ".join(" ".join(dict.fromkeys(ahead[b:b + BEATS]))
                                     for b in range(0, SECTION_BEATS, BEATS))}

    def _clean(self) -> None:
        files = sorted(self.out_dir.glob("s*_*.*"), key=lambda f: f.stat().st_mtime)
        for f in files[:-2 * KEEP_FILES]:
            f.unlink(missing_ok=True)


def serve(streamer: Streamer, port: int, open_browser: bool = True) -> None:
    page = PAGE.replace("__PRESETS__", json.dumps(PRESETS)).replace("__WORDS__", json.dumps(WORDS))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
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
                return self._send(page.encode(), "text/html; charset=utf-8")
            if path.startswith("/sections/"):
                f = streamer.out_dir / Path(path).name
                if f.suffix == ".wav" and f.exists():
                    return self._send(f.read_bytes(), "audio/wav")
            self._send(b"not found", "text/plain", 404)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if self.path == "/reset":
                with streamer.lock:
                    streamer.reset()
                return self._json({"ok": True})
            if self.path == "/section":
                try:
                    return self._json(streamer.next_section(body))
                except ValueError as e:
                    return self._json({"error": f"chords: {e}"}, 400)
                except Exception as e:  # show it on the page rather than hang the player
                    return self._json({"error": f"{type(e).__name__}: {e}"}, 500)
            self._send(b"not found", "text/plain", 404)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}/"
    print(f"demo at {url}  (Ctrl-C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Jazz solo, live</title>
<style>
body{font:15px/1.45 system-ui,sans-serif;max-width:860px;margin:28px auto;padding:0 16px;color:#191919}
h1{font-size:22px;margin:0 0 4px} .sub{color:#666;margin:0 0 18px}
.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:10px 0}
input[type=text],textarea,select{font:inherit;padding:7px 9px;border:1px solid #ccc;border-radius:6px}
#text{flex:1;min-width:300px} textarea{width:100%;box-sizing:border-box;height:52px}
button{font:inherit;padding:7px 14px;border:1px solid #bbb;border-radius:6px;background:#fff;cursor:pointer}
button.primary{background:#257de0;color:#fff;border-color:#257de0} button:disabled{opacity:.5}
.chip{padding:4px 10px;border-radius:14px;font-size:13px}
.panel{border:1px solid #e3e3e3;border-radius:10px;padding:12px 14px;margin:14px 0}
.now{font-size:17px} .label{color:#666;font-size:13px;text-transform:uppercase;letter-spacing:.04em}
.sliders label{display:inline-flex;gap:6px;align-items:center;margin-right:16px;font-size:14px}
.sliders output{min-width:2.6em;display:inline-block}
#status{color:#666;font-size:13px} .err{color:#b00020}
</style></head><body>
<h1>Jazz solo, live</h1>
<p class="sub">The model plays an endless solo over the changes. Type a description and press
Enter: the line moves toward it over the next section or two.</p>

<div class="panel">
 <div class="label">Description</div>
 <div class="row"><input id="text" type="text" placeholder="e.g. a sparse bluesy line down low"
   value="a medium swing tenor sax line"><button id="apply">Apply</button><button id="clear">No text</button></div>
 <div class="row" id="chips"></div>
 <div id="active" class="label"></div>
</div>

<div class="panel">
 <div class="label">Chord changes (bars separated by |, loops)</div>
 <div class="row"><select id="preset"></select><button id="applyChords">Apply changes</button></div>
 <textarea id="chords"></textarea>
</div>

<div class="panel sliders">
 <label>Tempo <input id="tempo" type="range" min="80" max="260" step="5" value="160"><output></output></label>
 <label>Guidance <input id="guidance" type="range" min="0" max="3" step="0.5" value="2"><output></output></label>
 <label>Breath <input id="phrasing" type="range" min="0" max="2" step="0.5" value="1"><output></output></label>
 <label>Temperature <input id="temperature" type="range" min="0.7" max="1.1" step="0.05" value="0.9"><output></output></label>
</div>

<div class="row"><button id="start" class="primary">Start</button><button id="stop" disabled>Stop</button>
 <span id="status"></span></div>

<div class="panel">
 <div class="label">Now playing</div>
 <div class="now" id="now">-</div>
 <div class="label" style="margin-top:8px">Coming next</div>
 <div id="next">-</div>
</div>

<script>
const PRESETS=__PRESETS__, WORDS=__WORDS__, $=id=>document.getElementById(id);
const MARGIN=2.5;            // seconds of audio kept queued beyond the current section
let run=0, ctx=null, gain=null, playing=false, nextStart=null, sources=[], late=0, timers=[];
let activeText=$('text').value, activeChords='';

for(const [name,ch] of Object.entries(PRESETS)){const o=document.createElement('option');o.value=ch;o.textContent=name;$('preset').appendChild(o)}
$('chords').value=activeChords=Object.values(PRESETS)[0];
$('preset').onchange=()=>{$('chords').value=$('preset').value;applyChords()};
$('applyChords').onclick=applyChords;
function applyChords(){activeChords=$('chords').value.trim();say('Changes applied: heard from the next section.')}
for(const w of WORDS){const b=document.createElement('button');b.className='chip';b.textContent=w;
  b.onclick=()=>{$('text').value=($('text').value+(($('text').value.trim())?', ':'')+w).trim();applyText()};$('chips').appendChild(b)}
$('text').addEventListener('keydown',e=>{if(e.key==='Enter')applyText()});
$('apply').onclick=applyText;
$('clear').onclick=()=>{$('text').value='';applyText()};
function applyText(){activeText=$('text').value.trim();showActive()}
function showActive(){const a=ahead();$('active').textContent='Active: '+(activeText?'"'+activeText+'"':'no text (chords only)')+
  (playing?' . heard in about '+Math.max(0,a).toFixed(0)+'-'+(a+secs()).toFixed(0)+' s':'')}
document.querySelectorAll('input[type=range]').forEach(r=>{const o=r.nextElementSibling;o.textContent=r.value;r.oninput=()=>o.textContent=r.value});
const secs=()=>8*60/(+$('tempo').value);
const ahead=()=>ctx&&nextStart!==null?nextStart-ctx.currentTime:0;
const say=(m,err)=>{$('status').textContent=m;$('status').className=err?'err':''};
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
const settings=()=>({text:activeText,chords:activeChords,tempo:+$('tempo').value,guidance:+$('guidance').value,
  phrasing:+$('phrasing').value,temperature:+$('temperature').value});
const describe=r=>'<b>'+(r.text?'"'+r.text+'"':'no text')+'</b> . bars '+r.bars+' . '+r.chords+' . '+r.notes+' notes';

$('start').onclick=async()=>{
  if(!activeChords){say('Enter some chord changes first.',1);return}
  ctx=new AudioContext(); gain=ctx.createGain(); gain.gain.value=0.9; gain.connect(ctx.destination);
  await fetch('/reset',{method:'POST',body:'{}'});
  playing=true; nextStart=null; late=0; $('start').disabled=true; $('stop').disabled=false; pump(++run)};
$('stop').onclick=stop;
async function stop(){playing=false; run++; sources.forEach(s=>{try{s.stop()}catch(e){}}); sources=[];
  timers.forEach(clearTimeout); timers=[];
  if(ctx){ctx.close();ctx=null} $('start').disabled=false; $('stop').disabled=true;
  $('now').textContent='-'; $('next').textContent='-'; say('Stopped.'); showActive()}

async function pump(me){
  const live=()=>playing&&me===run;   // false once stopped or restarted
  say('Generating the first section...');
  while(live()){
    if(nextStart!==null && ahead()>secs()+MARGIN){await sleep(100);showActive();continue}
    let r;
    try{const res=await fetch('/section',{method:'POST',body:JSON.stringify(settings())}); r=await res.json();
      if(!live())return;
      if(r.error){say(r.error,1);return stop()}
      const audio=await ctx.decodeAudioData(await (await fetch(r.url)).arrayBuffer());
      if(!live())return;
      if(nextStart===null||nextStart<ctx.currentTime+0.05){if(nextStart!==null)late++;nextStart=ctx.currentTime+0.15}
      const src=ctx.createBufferSource(); src.buffer=audio; src.connect(gain); src.start(nextStart);
      sources.push(src); src.onended=()=>{sources=sources.filter(s=>s!==src)};
      const startIn=(nextStart-ctx.currentTime)*1000;
      $('next').innerHTML=describe(r);
      timers.push(setTimeout(()=>{$('now').innerHTML=describe(r)},startIn));
      nextStart+=r.seconds;   // sections are exactly 2 bars; tails overlap into the next one
      say('Section '+r.index+' generated in '+r.gen_ms+' ms'+(late?' . late '+late+'x (gap in the audio)':''));
    }catch(e){if(live()){say('Error: '+e,1);stop()}return}
  }
}
showActive();
</script></body></html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", default="best.pt", help="a 'full' checkpoint, or 'latest'")
    ap.add_argument("--soundfont", help="default: $SOUNDFONT, else pretty_midi's General MIDI font")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--seed", type=int, help="fix the random draws (default: different every run)")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    import torch

    from src.feedback import default_soundfont, resolve_ckpt
    from src.generate import load_model

    soundfont = args.soundfont or default_soundfont()
    if not soundfont:
        raise SystemExit("no soundfont: pass --soundfont or set $SOUNDFONT")
    ckpt = resolve_ckpt(args.ckpt)
    model = load_model(ROOT / ckpt, "cuda" if torch.cuda.is_available() else "cpu")
    if model.conditioning != "full":
        raise SystemExit(f"{ckpt} is a '{model.conditioning}' model: it takes no text")
    serve(Streamer(model, soundfont, seed=args.seed), args.port, not args.no_browser)


if __name__ == "__main__":
    main()
