# hebrew-simplify

A Hebrew sentence simplifier for learners. It rewrites a complex Hebrew
sentence with common words and short sentences, keeping every fact, name
and number.

It has two halves:

1. **The dataset** (built on CPU, with the Claude API as the teacher):
   complex Hebrew Wikipedia sentences paired with simple rewrites, each
   rewrite checked by an automatic validator.
2. **The simplifier** (trained on a GPU): an mT5 model fine-tuned on that
   dataset, inside a "decision ladder" that only returns an output the
   validator accepts, with a word-by-word fallback when the model fails.

The full plan is in [PLAN_FINAL.md](PLAN_FINAL.md), the choices made
without asking are in [DECISIONS.md](DECISIONS.md), and the terms are
defined in [docs/GLOSSARY.md](docs/GLOSSARY.md).

## The pipeline

```
Hebrew Wikipedia
  |
  |-- 01_build_whitelist ----> data/whitelist.txt  (3,000 common lemmas)
  |-- 02_collect_sources ----> data/sources.jsonl  (30,000 hard sentences)
  |
  03_pilot ---------------> choose the Claude model and prompt
  04_generate (batches) ---> data/raw_pairs.jsonl  (Claude's rewrites)
  05_filter_pairs ---------> data/pairs_{train,dev,test}.jsonl  (validated)
  pack_for_gpu ------------> gpu_bundle.tar.gz
  |
  ======================  GPU machine (RUNBOOK.md)  ======================
  gpu_1_check -> gpu_2_train -> gpu_3_pick_checkpoint -> models/best/
  gpu_4_eval_fallback, gpu_5_evaluate -> reports/
  pack_results ------------> results_bundle.tar.gz
  |
  summarize_results -------> reports/SUMMARY.md
  simplify.py -------------> the command-line tool

simplify.py, for each sentence (the decision ladder):
  already simple? ---------------------------- yes -> return it (ALREADY_SIMPLE)
  a model candidate passes the validator? ---- yes -> return it (MODEL)
  the fallback's output passes? -------------- yes -> return it (FALLBACK)
  the fallback replaced some words? ---------- yes -> return it (PARTIAL)
  otherwise ------------------------------------------> the original (UNCHANGED)
```

## Setup

```bash
uv sync                               # CPU build of torch (the default)
uv sync --no-group cpu --group gpu    # on a CUDA machine (CUDA 13.2 build);
export UV_NO_SYNC=1                   # then keep uv run from switching back
cp .env.example .env     # then put your Anthropic API key in .env
```

The API key is only needed for scripts 03 and 04, which cost money. Every
other script runs without it.

## Running

Each step is one script under `scripts/`, run in the order above with
`uv run python scripts/<name>.py`. Every script has `--help`, writes a
review report to `reports/`, and never overwrites its outputs unless you
pass `--force`.

Simplify a sentence with the fallback alone (CPU, no trained model):

```bash
uv run python scripts/simplify.py --generator none --explain --text "<a Hebrew sentence>"
```

The GPU half is run by hand from [RUNBOOK.md](RUNBOOK.md).

## Rehearsal

Every script also takes `--rehearsal`: the real code on tiny inputs, with
a fake Claude client and fake models where those cost money or need a GPU,
writing everything under `rehearsal/`. To run the whole pipeline that way,
then again from a fresh clone as the GPU machine would:

```bash
uv run python scripts/rehearse.py
```

## Tests

```bash
uv run pytest            # fast tests, a few seconds
uv run pytest -m slow    # tests that load the real Hugging Face models
uv run ruff format && uv run ruff check
```
