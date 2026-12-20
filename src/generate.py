"""Sampling: nucleus (top-p) sampling with temperature, a grammar mask, and classifier-free
guidance on text.

Usage: python -m src.generate --ckpt outputs/checkpoints/<run>/best.pt --chords "Dm7 G7 | Cmaj7 | %" \
           --tempo 180 --text "a dense descending bebop line" --n 4 --out outputs/samples/

Generation runs n samples in parallel. Each step re-runs the decoder on the whole prefix (no KV
cache: phrases are ~150 tokens, so this is fast enough) and picks the next token:

1. Logits for the last position. With text guidance (conditioning='full', a non-empty --text,
   guidance != 1), the batch also holds n copies with an empty caption, and the logits become
   uncond + guidance * (cond - uncond). Training's caption dropout is what makes the empty
   caption a valid unconditional model.
2. The grammar mask (Grammar) removes every token that would make the sequence invalid.
   With phrasing > 0, Phrasing adds a "breath" bias first (see that class).
3. Nucleus sampling: divide by temperature, keep the smallest set of tokens whose probability
   adds up to top_p, sample from it. temperature=0 means greedy.

The grammar (REMI without velocity): BOS Bar, then per note Position Pitch Duration, with
Positions strictly increasing within a bar (so one note per onset: lines are monophonic),
exactly `bars` Bar tokens, then EOS. Positions are refused once the remaining length budget
(max_len) is only enough to close the phrase, so every sample ends cleanly.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from src.data.chords import parse
from src.model.solo_model import SoloModel
from src.tokens import chord_vocab, remi

ROOT = Path(__file__).resolve().parents[1]


def parse_changes(s: str, beats_per_bar: int = 4) -> list[str]:
    """'Dm7 G7 | Cmaj7' -> one chord symbol per beat.

    Bars are separated by '|'. The chords in a bar share its beats evenly, with any remainder
    going to the earlier chords (3 chords in 4/4 -> 2+1+1). A bar holding only '%' repeats the
    previous bar; an empty bar holds the previous chord.
    """
    beats: list[str] = []
    prev_bar = ["NC"]
    for bar in s.strip().strip("|").split("|"):
        syms = bar.split()
        if syms == ["%"]:
            syms = prev_bar
        elif not syms:
            syms = [beats[-1] if beats else "NC"]
        if len(syms) > beats_per_bar:
            raise ValueError(f"bar {bar!r} has more chords than beats")
        base, extra = divmod(beats_per_bar, len(syms))
        for i, sym in enumerate(syms):
            beats += [sym] * (base + (1 if i < extra else 0))
        prev_bar = syms
    return beats


# ---------------------------------------------------------------- grammar

class _Vocab:
    """Token ids grouped by kind, built once."""

    def __init__(self):
        v = remi.vocab()
        self.size = len(v)
        self.pad, self.bos, self.eos, self.bar = v[remi.PAD], v[remi.BOS], v[remi.EOS], v[remi.BAR]
        self.position = {int(n.split("_")[1]): i for n, i in v.items() if n.startswith("Position_")}
        self.pitch = {int(n.split("_")[1]): i for n, i in v.items() if n.startswith("Pitch_")}
        self.duration = [i for n, i in v.items() if n.startswith("Duration_")]
        self.kind = {}
        for n, i in v.items():
            self.kind[i] = n.split("_")[0]  # PAD BOS EOS Bar Position Pitch Duration
        self.pos_of = {i: p for p, i in self.position.items()}


_VOCAB: _Vocab | None = None


def _vocab() -> _Vocab:
    global _VOCAB
    if _VOCAB is None:
        _VOCAB = _Vocab()
    return _VOCAB


class Grammar:
    """Which tokens may come next in one sequence. Feed it each token with step()."""

    def __init__(self, bars: int, max_len: int, pitch_range: tuple[int, int] | None = None):
        V = _vocab()
        self.bars, self.max_len = bars, max_len
        self.last, self.length = None, 0     # kind of the last token, tokens so far
        self.bars_seen, self.pos = 0, -1     # Bar tokens so far, last Position in this bar
        lo, hi = pitch_range or (remi.PITCH_MIN, remi.PITCH_MAX)
        self._pitch_mask = self._mask([i for p, i in V.pitch.items() if lo <= p <= hi])
        self._dur_mask = self._mask(V.duration)

    _cache: dict = {}

    @staticmethod
    def _mask(ids) -> torch.Tensor:
        """Shared (read-only) mask for a set of ids; built once per distinct set."""
        key = tuple(ids)
        m = Grammar._cache.get(key)
        if m is None:
            m = torch.zeros(_vocab().size, dtype=torch.bool)
            m[list(key)] = True
            Grammar._cache[key] = m
        return m

    def context(self) -> tuple[int, int]:
        """(bar_pos, beat) of the last token fed in, as remi.token_context computes them."""
        pos = max(self.pos, 0)
        return pos, max(self.bars_seen - 1, 0) * remi.BEATS_PER_BAR + pos // remi.TICKS_PER_BEAT

    @property
    def done(self) -> bool:
        return self.last in ("EOS", "PAD")

    def allowed(self) -> torch.Tensor:
        """Bool mask [vocab] of tokens allowed next."""
        V = _vocab()
        if self.last is None:
            return self._mask([V.bos])
        if self.done:
            return self._mask([V.pad])
        if self.last == "BOS":
            return self._mask([V.bar])
        if self.last == "Position":
            return self._pitch_mask
        if self.last == "Pitch":
            return self._dur_mask
        # after Bar or Duration: a later Position in this bar, the next Bar, or EOS
        ids = [V.bar] if self.bars_seen < self.bars else [V.eos]
        # a new note costs Position Pitch Duration, then the remaining Bars and EOS must fit
        closing = 3 + (self.bars - self.bars_seen) + 1
        if self.bars_seen >= 1 and self.length + closing <= self.max_len:
            ids += [i for p, i in V.position.items() if p > self.pos]
        return self._mask(ids)

    def step(self, token: int) -> None:
        V = _vocab()
        if not self.allowed()[token]:
            raise ValueError(f"token {remi.ids_to_strings([token])[0]} not allowed here")
        kind = V.kind[token]
        if kind == "Bar":
            self.bars_seen, self.pos = self.bars_seen + 1, -1
        elif kind == "Position":
            self.pos = V.pos_of[token]
        self.last, self.length = kind, self.length + 1


def allowed_mask(prev_tokens: list[int], bars: int, max_len: int,
                 pitch_range: tuple[int, int] | None = None) -> torch.Tensor:
    """Bool mask [vocab] of tokens allowed after prev_tokens (which must start with BOS)."""
    g = Grammar(bars, max_len, pitch_range)
    for t in prev_tokens:
        g.step(t)
    return g.allowed()


def continuation_prefix(notes: list[dict], bars: int) -> list[int]:
    """Tokens for `bars` bars of already-played notes (ticks from their first bar), to pass as
    sample_batch(prefix=...): the model then continues the line from them. A sliding window: keep
    the last 2 bars, generate a 4-bar phrase, play its new bars 3-4."""
    return remi.encode({"notes": notes, "bars": bars})[:-1]     # drop EOS


# ---------------------------------------------------------------- phrasing

class Phrasing:
    """Decode-time "breath" rule for one sequence: an additive logit bias, no training.

    Real Weimar phrases break into groups of notes separated by rests: the longest run with no
    rest of an eighth note or more has a median of 14 notes. The model's runs are longer (median
    23), which is part of why its lines sound like they never breathe. Once the current run
    reaches RUN_START notes, every Position that would start the next note less than GAP ticks
    after the last note ends gets -STEP per note over the threshold (at most -CAP), times the
    strength passed to sample_batch(phrasing=...). The mass moves to later Positions (a rest)
    and to the Bar token. Nothing is forbidden, so the grammar and captions still decide.

    strength 1: at a 15-note run an immediate next note is ~20x less likely (bias -3).
    """

    GAP = remi.TICKS_PER_BEAT // 2       # an eighth rest ends a run
    RUN_START, STEP, CAP = 10, 0.5, 3.0
    BAR_TICKS = remi.TICKS_PER_BEAT * remi.BEATS_PER_BAR

    def __init__(self):
        V = _vocab()
        self.bars_seen, self.pos, self.last = 0, 0, None
        self.prev_end, self.run, self.onset = None, 0, None
        if not hasattr(Phrasing, "_dur_ticks"):
            Phrasing._dur_ticks = {}
            for name, i in remi.vocab().items():
                if name.startswith("Duration_"):
                    beats, ticks, res = (int(x) for x in name.split("_")[1].split("."))
                    Phrasing._dur_ticks[i] = beats * res + ticks
            Phrasing._pos_ids = torch.tensor(sorted(V.position.values()))
            Phrasing._pos_ticks = torch.tensor([V.pos_of[int(i)] for i in Phrasing._pos_ids])

    def step(self, token: int) -> None:
        V = _vocab()
        kind = V.kind[token]
        if kind == "Bar":
            self.bars_seen += 1
        elif kind == "Position":
            onset = (self.bars_seen - 1) * self.BAR_TICKS + V.pos_of[token]
            if self.prev_end is not None and onset - self.prev_end >= self.GAP:
                self.run = 0
            self.onset = onset
        elif kind == "Duration":
            self.prev_end = self.onset + self._dur_ticks[token]
            self.run += 1
        self.last = kind

    def bias(self) -> torch.Tensor | None:
        """Bias [vocab] for the next token, or None when the rule doesn't apply."""
        over = self.run - self.RUN_START + 1
        if self.last not in ("Bar", "Duration") or over <= 0 or self.prev_end is None:
            return None
        onsets = (self.bars_seen - 1) * self.BAR_TICKS + self._pos_ticks
        too_soon = onsets - self.prev_end < self.GAP
        b = torch.zeros(_vocab().size)
        b[self._pos_ids[too_soon]] = -min(self.STEP * over, self.CAP)
        return b


# ---------------------------------------------------------------- sampling

def nucleus(logits: torch.Tensor, temperature: float = 0.9, top_p: float = 0.9,
            generator: torch.Generator | None = None) -> torch.Tensor:
    """Sample one token per row of logits [B, vocab] (masked tokens at -inf). temperature=0
    is greedy."""
    if temperature <= 0:
        return logits.argmax(-1)
    probs = torch.softmax(logits / temperature, -1)
    sorted_p, idx = probs.sort(-1, descending=True)
    # drop a token if the tokens ranked above it already reach top_p (the top one always stays)
    sorted_p = sorted_p.masked_fill(sorted_p.cumsum(-1) - sorted_p >= top_p, 0.0)
    choice = torch.multinomial(sorted_p, 1, generator=generator)
    return idx.gather(-1, choice).squeeze(-1)


@torch.no_grad()
def sample(model: SoloModel, chords: list[str], text: str = "", bars: int | None = None,
           n: int = 1, temperature: float = 0.9, top_p: float = 0.9, guidance: float = 2.0,
           seed: int | None = None, pitch_range: tuple[int, int] | None = None,
           phrasing: float = 0.0) -> list[dict]:
    """Generate n phrases over `chords` (one symbol per beat, bars * 4 of them).

    Returns phrase dicts {"notes", "bars", "chords", "text", "tokens"}, notes in ticks as in
    data/phrases. `text` is ignored unless the model was trained with conditioning='full'.
    """
    if bars is not None and len(chords) != bars * remi.BEATS_PER_BAR:
        raise ValueError(f"{len(chords)} chords for {bars} bars: need one per beat")
    return sample_batch(model, [(chords, text)], n=n, temperature=temperature, top_p=top_p,
                        guidance=guidance, seed=seed, pitch_range=pitch_range,
                        phrasing=phrasing)[0]


@torch.no_grad()
def sample_batch(model: SoloModel, jobs: list[tuple[list[str], str]], n: int = 1,
                 temperature: float = 0.9, top_p: float = 0.9, guidance: float = 2.0,
                 seed: int | None = None, pitch_range: tuple[int, int] | None = None,
                 phrasing: float = 0.0, prefix: list[int] | None = None) -> list[list[dict]]:
    """n phrases for each (chords, text) job, all sampled together in one batch.

    prefix: tokens every row starts from (BOS first, no EOS), e.g. the opening bars of a phrase
    to continue (see continuation_prefix). It must follow the grammar; sampling picks up after
    it, and the returned tokens and notes include it.

    phrasing > 0 turns on the Phrasing breath rule with that strength (0 = off, the model as
    trained).

    Returns one list of n phrase dicts per job, as sample() does. Each step runs one forward
    pass over every row (plus an unconditioned copy of each row when guidance is on).
    """
    model.eval()
    device = next(model.parameters()).device
    for chords, _ in jobs:
        if not chords or len(chords) % remi.BEATS_PER_BAR:
            raise ValueError(f"{len(chords)} chords: need one per beat, whole bars")
    max_len = model.decoder.max_len
    generator = torch.Generator(device).manual_seed(seed) if seed is not None else None

    texts = [text if model.conditioning == "full" and text.strip() else "" for _, text in jobs]
    guided = guidance != 1.0 and any(texts)
    R = len(jobs) * n                       # sampled rows; job j owns rows j*n .. j*n+n-1
    rows = 2 * R if guided else R           # the second half are the unconditioned copies
    job_of = [j for j in range(len(jobs)) for _ in range(n)]
    N = max(len(c) for c, _ in jobs)
    chord_rows = [[chord_vocab.chord_to_id(parse(c)) for c in jobs[j][0]] for j in job_of]
    chord_rows = [r + [chord_vocab.PAD_ID] * (N - len(r)) for r in chord_rows]
    chord_ids = torch.tensor(chord_rows * (2 if guided else 1), device=device)
    captions = [texts[j] for j in job_of] + ([""] * R if guided else [])
    static = {"chord_ids": chord_ids, "captions": captions}
    memory = model.encode(static)

    V = _vocab()
    grammars = [Grammar(len(jobs[j][0]) // remi.BEATS_PER_BAR, max_len, pitch_range) for j in job_of]
    ids = torch.full((rows, max_len), V.pad, dtype=torch.long, device=device)
    bar_pos = torch.zeros((rows, max_len), dtype=torch.long, device=device)
    beat = torch.zeros((rows, max_len), dtype=torch.long, device=device)
    phrasers = [Phrasing() for _ in grammars] if phrasing > 0 else []
    start = list(prefix) if prefix else [V.bos]
    if start[0] != V.bos or len(start) >= max_len:
        raise ValueError("prefix must start with BOS and fit in max_len")
    for k, tok in enumerate(start):
        for g in grammars:
            g.step(tok)                     # raises if the prefix breaks the grammar
        for ph in phrasers:
            ph.step(tok)
        pos, bt = grammars[0].context()
        ids[:, k], bar_pos[:, k], beat[:, k] = tok, pos, bt
    t = len(start)                          # tokens so far in every row
    while not all(g.done for g in grammars) and t < max_len:
        logits = model({**static, "ids": ids[:, :t], "bar_pos": bar_pos[:, :t],
                        "beat": beat[:, :t]}, memory=memory)[:, -1].float()
        if guided:
            cond, uncond = logits[:R], logits[R:]
            logits = uncond + guidance * (cond - uncond)
        for r, ph in enumerate(phrasers):
            b = ph.bias()
            if b is not None:
                logits[r] += phrasing * b.to(device)
        mask = torch.stack([g.allowed() for g in grammars]).to(device)
        nxt = nucleus(logits.masked_fill(~mask, float("-inf")), temperature, top_p, generator)
        ctx = []
        for r, (g, tok) in enumerate(zip(grammars, nxt.tolist())):
            g.step(tok)
            ctx.append(g.context())
            if phrasers:
                phrasers[r].step(tok)
        ctx = torch.tensor(ctx, device=device)
        reps = 2 if guided else 1
        ids[:, t] = nxt.repeat(reps)
        bar_pos[:, t] = ctx[:, 0].repeat(reps)
        beat[:, t] = ctx[:, 1].repeat(reps)
        t += 1

    seqs = ids[:R, :t].tolist()
    out = [[] for _ in jobs]
    for j, s in zip(job_of, seqs):
        if V.eos in s:
            s = s[:s.index(V.eos) + 1]
        out[j].append({**remi.decode(s), "chords": list(jobs[j][0]), "text": texts[j], "tokens": s})
    return out


# ---------------------------------------------------------------- checkpoints / CLI

def load_model(ckpt_path: str | Path, device: str | torch.device = "cpu") -> SoloModel:
    """Rebuild a SoloModel from a train.py checkpoint (best.pt)."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = SoloModel(ckpt["model_cfg"], ckpt["train_cfg"]["conditioning"])
    trained, here = ckpt["model"]["decoder.tok.weight"].shape[0], model.decoder.tok.weight.shape[0]
    if trained != here:
        raise SystemExit(f"{ckpt_path} was trained with a {trained}-token vocabulary but this "
                         f"environment builds {here}: the miditok version differs (see "
                         f"environment.yml for the pinned one)")
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--chords", required=True, help='changes, e.g. "Dm7 G7 | Cmaj7 | %%"')
    ap.add_argument("--tempo", type=int, default=160, help="written into the MIDI files")
    ap.add_argument("--text", default="")
    ap.add_argument("--bars", type=int, help="repeat or cut the changes to this many bars")
    ap.add_argument("--n", type=int, default=4, help="samples to generate")
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--guidance", type=float, default=2.0)
    ap.add_argument("--phrasing", type=float, default=0.0,
                    help="breath rule strength (0 = off; 1 = moderate; see Phrasing)")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--out", default="outputs/samples")
    args = ap.parse_args()

    chords = parse_changes(args.chords)
    if len(chords) % remi.BEATS_PER_BAR:
        raise SystemExit("changes must fill whole bars")
    if args.bars:
        need = args.bars * remi.BEATS_PER_BAR
        chords = (chords * (need // len(chords) + 1))[:need]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(args.ckpt, device)
    if args.text and model.conditioning != "full":
        print(f"note: this is a '{model.conditioning}' model; --text is ignored")
    phrases = sample(model, chords, args.text, n=args.n, temperature=args.temperature,
                     top_p=args.top_p, guidance=args.guidance, seed=args.seed,
                     phrasing=args.phrasing)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for i, p in enumerate(phrases):
        remi.to_midi(p, out / f"sample_{i:03d}.mid", tempo=args.tempo)
    # A list of phrase dicts (data/phrases format), so src.render can read it with --index and
    # play each sample over the exact per-beat chords it was generated on.
    settings = {k: v for k, v in vars(args).items() if k != "out"}
    records = [{"phrase_id": f"sample_{i:03d}",
                **{k: v for k, v in p.items() if k != "tokens"},
                "meta": {**settings, "tempo": args.tempo}}
               for i, p in enumerate(phrases)]
    (out / "samples.json").write_text(json.dumps(records, indent=1))
    print(f"{len(phrases)} samples -> {out} (notes per sample: "
          f"{[len(p['notes']) for p in phrases]})")
    print(f"listen: python -m src.render {out / 'samples.json'} --index 0 --out outputs/audio/")


if __name__ == "__main__":
    main()
