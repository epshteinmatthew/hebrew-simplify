# Track 2 GPU Runbook: Multi-Level A1–N1 News Student

Follow these commands on a CUDA GPU machine (e.g. Vast.ai RTX 4090 / L40S, 24+ GB VRAM) after cloning/pulling `main` (which already contains the pipeline code) and syncing `data/news_sources.jsonl` + `data/whitelist.txt` + `data/lemma_counts.tsv`.

## 1. Environment setup

```bash
uv sync --no-group cpu --group gpu
export UV_NO_SYNC=1
```

## 2. Generate multi-level silver pairs (`a1`, `a2`, `b1`, `b2`)

`data/news_sources.jsonl` already has `9,000` Hebrew news sentences (`biunlp/HeSum`) + `6,000` Wikipedia sentences, ordered with news first. `A2` specifically targets ~1-year university learners unpacking political/legal jargon into plain everyday Hebrew.

- Quick smoke run (or `--domains news --limit 6000` for news-first training):

```bash
uv run python scripts/news_2_generate.py \
  --domains news \
  --limit 6000 \
  --levels a1 a2 b1 b2 \
  --batch-size 16 \
  --resume
```

(Pass `--4bit` only if VRAM < 24 GB.)

## 3. Filter pairs strictly per level

Enforces meaning similarity (`0.75–0.80`), tense preservation, names/numbers preservation, zero pronoun hallucinations, zero `lemma=None` corrupted verbs, and A1–B2 length limits while allowing noun-to-clause circumlocution on `a1`/`a2`:

```bash
uv run python scripts/news_3_filter.py --force
cat reports/news_filter.md
```

## 4. Train multi-level `DictaLM-3.0-1.7B-Instruct` LoRA & export `Q4_K_M` GGUF

```bash
uv run python scripts/news_4_train_student.py \
  --max-epochs 4 \
  --batch-size 8 \
  --max-per-level 4000 \
  --export-gguf /opt/llama.cpp
```

This writes:
- `models/news_student/hebsimp-news-q4_k_m.gguf`
- `models/news_student/model_meta.json` (announces `["a1", "a2", "b1", "b2"]` so `server.py` automatically routes `A1`/`A2` through the fast distilled `1.7B` GGUF on Pass 1)

## 5. Bring back artifacts to CPU laptop

Download `models/news_student/hebsimp-news-q4_k_m.gguf`, `models/news_student/model_meta.json`, and `reports/news_filter.md` into the local repo, then run `uv run python scripts/serve.py`.
