# hebrew-simplify

Builds about 20,000 validated (complex → simple) Hebrew sentence pairs for
fine-tuning a seq2seq simplification model. The full plan, step by step,
is in [PLAN.md](PLAN.md); the terms are defined in
[docs/GLOSSARY.md](docs/GLOSSARY.md).

## Setup

```bash
uv sync
cp .env.example .env   # then put your Anthropic API key in .env (Step 3 on)
```

`pyproject.toml` installs the CPU-only build of torch, because the machine
this was set up on has no NVIDIA GPU. On a CUDA machine, remove the
`pytorch-cpu` index and `[tool.uv.sources]` entry, then run `uv sync`.

## Running

Each step has one script under `scripts/`, and they run in order:

```bash
uv run scripts/00_smoke_test.py
```

Scripts never overwrite an existing output unless you pass `--force`.

## Tests

```bash
uv run pytest -m "not slow"
```

Tests marked `slow` load the real Hugging Face models.
