Hand-written descriptions of real test phrases, used to check that the model follows wording it
never trained on. Never trained on.

## Setup (already done)

    python -m src.eval.human_test --prepare 50

This picked 50 test-split phrases (no overlapping bars) and wrote `descriptions.jsonl`: one empty
row per phrase, author A. It also rendered each phrase to
`clips/NN_<phrase_id>.wav`, where NN is its position in the file. `--prepare` refuses to
overwrite a file that already has any text written in it.

## Filling it in

Listen to `clips/01_....wav`, then fill in the `text` of the first row with that phrase_id, and
so on. Describe what you hear in your own words, the way a player would. Don't use the caption
words on purpose.

    {"phrase_id": "weimar_219_b038", "author": "A", "text": "a busy, chromatic line that climbs into the high register"}

Rows left empty are skipped, so
the test can run on a partly filled file.

## Running

    python -m src.eval.human_test --ckpt best.pt --k 4

For every feature word, it reports how often the generated samples match the described phrase,
with the description and without any text.
