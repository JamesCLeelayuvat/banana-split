# Text-Controlled Jazz Solo Generation

A 6.1M-parameter Transformer that improvises jazz lines over chord changes and follows plain-English directions such as *"sparse and played down low"* or *"with lots of triplets."* Built in PyTorch, from the captioned dataset through training, DPO post-training and evaluation.

**[Read the paper (PDF)](report/Final_Report.pdf)** · [Results](#results) · [How it works](#how-it-works) · [Run it](#run-it)

![Piano rolls of four generated phrases, one per caption, over the same chords](docs/figures/demo_piano_roll.png)

*Same chords, same random seed, four captions. Each is the first sample drawn, not a pick from many. Listen with a backing band: [sparse, low](docs/audio/sparse_low.mp3) · [dense, high](docs/audio/dense_high.mp3) · [descending](docs/audio/descending.mp3) · [triplets](docs/audio/triplets.mp3)*

## Highlights

- **Text control works.** Generated phrases have **85%** of the features their caption asks for, against 38% without the caption (200 held-out prompts, guidance 2).
- **Captions move the feature they name.** Swapping "played down low" for "played up high" raises the average pitch by 19 semitones. All six swaps we tested had large effects (Cohen's *d* from 1.5 to 9.6).
- **We built the dataset.** No corpus pairs jazz solos with descriptions, so we cut 427 transcribed solos into 13,834 four-bar phrases, measured their musical features, and had an LLM write three captions for each.
- **We tested four ways to improve the model and report what happened.** Pre-training, a shorter learning-rate schedule, DPO on an automatic reward, and DPO on human ratings each made little or no difference.

## Results

### Does the model follow the caption?

*Caption match* is the share of features named in the caption that the generated phrase has. Guidance is the classifier-free guidance strength; 0 ignores the caption.

| Guidance | Caption match | On-beat chord tones | Distance from real solos (lower is closer) |
| --- | --- | --- | --- |
| 0 (chords only) | 0.376 | 0.524 | 0.53 |
| 1 | 0.758 | **0.533** | **0.33** |
| 2 (default) | 0.846 | 0.520 | 0.40 |
| 3 | **0.869** | 0.504 | 0.57 |
| Real solos | – | 0.551 | 0 |

Captions also bring the output closer to real jazz, until guidance gets too strong.

### Does each phrase control the right feature?

We changed one phrase in a fixed caption and measured every feature. The diagonal is the feature the words name.

![Effect of swapping one caption phrase on six measured features](report/jazz_figures/control.png)

The named feature moves most in every row. The controls are not fully independent: asking for triplets also makes a line denser, for example. "Ascending" and "outside" are the weakest, reaching their target range in only about half of samples.

### What did not help

| Experiment | Outcome |
| --- | --- |
| Pre-training on POP909 pop melodies | Faster start, nearly the same finish: validation loss 1.651 vs 1.662 |
| Shorter learning-rate schedule (25 epochs), also pre-trained | Slightly worse: 1.674 |
| DPO with a caption-match reward | No real change: caption match 0.859 → 0.854; blind A/B test split 10–8 on caption fit |
| DPO on 188 human A/B choices | Memorized its training choices, but ranked only 57% of 28 held-out choices correctly (chance is 50%) |

![Validation loss per epoch for the three training runs](docs/figures/val_loss.png)

Text control was already strong before DPO, which left little to gain. The [paper](report/Final_Report.pdf) has the full analysis.

### Limitations

- Listeners can still hear the difference: in 31 real-versus-generated pairs, the rater chose the generated phrase only 7 times.
- Each listening test had a single rater, one of the authors.
- Training captions and the caption-match metric use the same feature definitions. A test on free-form human descriptions is implemented but has not been run.
- The chords-only baseline is the full model with its caption removed, not a separately trained model.
- Phrases are four bars long, so the model does not learn the structure of a whole solo.

## How it works

```mermaid
flowchart LR
    cap["Caption"] --> te["Text encoder<br/>(frozen MiniLM)"]
    ch["Chords,<br/>one per beat"] --> ce["Chord encoder<br/>(2 layers)"]
    te --> mem["Memory"]
    ce --> mem
    tok["Notes so far<br/>+ current chord"] --> dec["Decoder<br/>(4 layers)"]
    mem -->|cross-attention| dec
    dec --> out["Next note token"]
    out --> midi["MIDI → audio<br/>with backing band"]

    classDef frozen fill:#dbe9fb,stroke:#257de0,color:#191919
    classDef trained fill:#fde4d6,stroke:#f47230,color:#191919
    class te frozen
    class ce,mem,dec trained
```

- **Data.** Solos from the [Weimar Jazz Database](https://jazzomat.hfm-weimar.de/) are quantized to 12 ticks per beat and split by solo, so overlapping phrases never leak between training and test. Training phrases are transposed at random.
- **Captions.** Register, density, contour, rhythm and harmony are measured for each phrase and mapped to words. Gemini turns the words into natural captions, guided by 30 hand-written examples.
- **Model.** An encoder-decoder Transformer over 276 REMI-style note tokens (bar, position, pitch, duration). The decoder sees the current chord directly and reads the full progression and caption through cross-attention.
- **Generation.** Nucleus sampling with classifier-free guidance, enabled by dropping 15% of captions in training. A grammar mask rules out invalid token sequences.
- **Post-training.** DPO on pairs of the model's own samples, ranked by an automatic reward or by human choices in a browser rating page.

## Run it

Tested with Python 3.11 on Windows 11 and on Google Colab (T4 GPU).

```bash
conda env create -f environment.yml
conda activate jazz-solo-gen
pytest
```

Audio also needs [FluidSynth](https://www.fluidsynth.org/) (on `PATH` or `$FLUIDSYNTH`) and a General MIDI soundfont (`$SOUNDFONT`). Datasets and trained weights are not in the repository, so generating music means training a model first.

**Generate a phrase and render it to audio**

```bash
python -m src.generate --ckpt outputs/checkpoints/<run>/best.pt \
    --chords "Dm7 | G7 | Cmaj7 | Cmaj7" --text "a sparse, descending line down low" --out outputs/samples
python -m src.render outputs/samples/samples.json --index 0 --out outputs/audio
```

**Live demo**: an endless solo in the browser that you steer by typing while it plays.

```bash
python -m src.demo --ckpt outputs/checkpoints/<run>/best.pt
```

<details>
<summary><b>Reproduce the data, training and evaluation</b></summary>

**Data.** Download `wjazzd.db` from the [Weimar Jazz Database](https://jazzomat.hfm-weimar.de/) to `data/raw/wjazzd.db`, then:

```bash
python -m src.data.phrases                       # cut and split phrases
python -m src.captions.features                  # measure features
python -m src.captions.caption_llm submit        # needs GEMINI_API_KEY (env or .env)
python -m src.captions.caption_llm collect       # write captions
```

**Train.** Runs log to Weights & Biases; pass `--no-wandb` to turn that off.

```bash
# the baseline used a 100-epoch schedule; the config default is now 25
python -m src.train --config configs/train.yaml --max-epochs 100

# optional: pre-train on POP909, then fine-tune
git clone https://github.com/music-x-lab/POP909-Dataset data/raw/pop909
python -m src.data.phrases --source pop909
python -m src.train --config configs/pretrain_pop909.yaml
python -m src.train --config configs/finetune_weimar.yaml --init-from outputs/checkpoints/<pop909 run>/best.pt
```

**Post-train.**

```bash
python -m src.dpo --ckpt <run>/best.pt                  # automatic reward
python -m src.feedback rate --ckpt <run>/best.pt --vary  # rate pairs in the browser
python -m src.feedback train --ckpt <run>/best.pt        # DPO on those ratings
```

**Evaluate.**

```bash
python -m src.eval.control_test --ckpt <run>/best.pt     # guidance sweep and caption swaps
python -m src.eval.conditioning_ablation <run>/best.pt   # which inputs the model relies on
python -m src.eval.compare --model full=<run>/best.pt    # chord fit, diversity, copying
python -m src.eval.blind_test prepare --before <original>/best.pt --after <dpo>/best.pt --pairs 20
python -m src.eval.blind_test score outputs/listening_test/<test> answers_*.csv
```

On Colab, use the notebooks in [`notebooks/`](notebooks/) for pre-training, DPO and the control test. They read the prepared `data/` folders from a `weimar_data.zip` on Google Drive.

</details>

## Repository guide

| Path | Contents |
| --- | --- |
| [`src/data/`](src/data/), [`src/tokens/`](src/tokens/) | Dataset loaders, chord parser, phrase cutting, tokenizer |
| [`src/captions/`](src/captions/) | Feature measurement and LLM captioning |
| [`src/model/`](src/model/) | Text encoder, chord encoder, decoder |
| [`src/train.py`](src/train.py), [`src/dpo.py`](src/dpo.py), [`src/feedback.py`](src/feedback.py) | Training, DPO, human-feedback DPO |
| [`src/generate.py`](src/generate.py), [`src/render.py`](src/render.py), [`src/demo.py`](src/demo.py) | Sampling, audio rendering, live demo |
| [`src/eval/`](src/eval/) | Control test, ablation, chord fit, diversity, listening test |
| [`tests/`](tests/) | 205 pytest tests |
| [`docs/`](docs/) | Original design document, figures and the data behind them |
| [`report/`](report/) | Paper and LaTeX source |

## Authors and acknowledgments

By **James Leelayuvat** and **Maxwell Sindel-Dempcy**, for COMP 395 (Machine Learning) at Occidental College, fall 2026.

Data: [Weimar Jazz Database](https://jazzomat.hfm-weimar.de/) (Pfleiderer et al., 2017) and [POP909](https://github.com/music-x-lab/POP909-Dataset). Related work is cited in the [paper](report/Final_Report.pdf).

**AI assistance.** Claude Code was used throughout as a coding assistant, including for substantial parts of the implementation and this README. Gemini wrote the training captions. Details and transcripts are in [`ai_logs/`](ai_logs/).
