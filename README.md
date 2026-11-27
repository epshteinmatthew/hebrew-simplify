# hebrew-simplify

An offline, 100% open-weight Hebrew text and news simplifier for learners. It rewrites complex Hebrew into everyday vocabulary and shorter sentences across five proficiency levels (**A1**, **A2**, **B1**, **B2**, **N1**) while preserving names, numbers, tense, and meaning.

## What's inside

- **Local Demo & HTTP/SSE Server (`scripts/serve.py`, `src/hebsimp/server.py`):** Runs completely offline on CPU at `http://127.0.0.1:8000`, streaming sentence-by-sentence results with a **Show changes** word-level diff view and an optional **Simplify again** (Pass 2+) unpacking pass.
- **Browser Extension (`extension/`):** Manifest V3 Chrome/Edge/Firefox extension for simplifying Hebrew web pages across `A1–N1` levels and explaining unfamiliar words via inline/parenthetical Hebrew circumlocution.
- **Multi-Rung Validator & Decision Ladder (`src/hebsimp/validator.py`, `src/hebsimp/simplifier.py`):** Uses `dicta-il/dictabert-joint` morphology, frequency whitelists, `sentence-transformers/LaBSE` semantic similarity, and `dicta-il/dictabert` masked-word fallback so rewrites never silently drop people, numbers, or tense.
- **Two-Model Local Runtime (`models/`):**
  - **Pass 1 Student:** Distilled `DictaLM-3.0-1.7B-Instruct` (`Q4_K_M` GGUF, `models/news_student/hebsimp-news-q4_k_m.gguf`) fine-tuned on `A1–B2` pairs distilled from `Gemma-3-27B-it`.
  - **Circumlocution & Unpacking (`7B`):** `DictaLM-2.0-Instruct` (`Q4_K_M` GGUF, `models/circumlocution/dictalm2.0-instruct.Q4_K_M.gguf`) for Pass 2+ sentence unpacking and 1-word learner definitions (`התחייבנו` -> `לקחנו על עצמנו`).

## Setup

```bash
uv sync                               # CPU build (default for local serving/testing)
uv sync --no-group cpu --group gpu    # CUDA build (only needed on GPU training hosts)
```

For local GGUF serving (`--generator gguf`), install `llama-cpp-python` if not already installed in `.venv` (`uv pip install llama-cpp-python`).

## Quickstart

### 1. Web Demo & Local API Server

```bash
uv run python scripts/serve.py
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser:
- Choose a target level (`A1`–`N1`) and paste Hebrew text.
- Toggle **Show changes** to inspect inline word-level additions and removals.
- Click **Simplify again** to run Pass 2+ circumlocution unpacking on dense passages.
- Pass `--online` on first run if `dictabert-joint`, `dictabert`, or `LaBSE` are not yet in the local Hugging Face cache (`HF_HUB_OFFLINE=1` is enabled by default).

### 2. Command-Line Simplifier

```bash
uv run python scripts/simplify.py --generator gguf --rungs --explain --text "<Hebrew sentence or paragraph>"
```

To test the morphology-checked `DictaBERT` word-swap fallback without any generator model:

```bash
uv run python scripts/simplify.py --generator none --explain --text "<Hebrew sentence>"
```

### 3. Browser Extension

Load the `extension/` directory as an unpacked extension (`chrome://extensions` in Chrome/Edge, or `about:debugging` temporary add-on in Firefox) while `scripts/serve.py` is running on `127.0.0.1:8000`.

### 4. Tests & Linting

```bash
uv run pytest                         # fast unit tests
uv run pytest -m slow                 # tests that load real Hugging Face models
uv run ruff format --check && uv run ruff check
```

## Documentation

- **[How the code works (`docs/ARCHITECTURE.md`)](docs/ARCHITECTURE.md)** — Serving flow, validation rules, `A1–N1` proficiency rungs, circumlocution guards, browser extension architecture, open-weight distillation & training scripts, and module index.
- **[Glossary (`docs/GLOSSARY.md`)](docs/GLOSSARY.md)** — Linguistics and Hebrew NLP concepts (prefixes, lemmas, construct chains, niqqud, LaBSE, SARI) referenced in module docstrings.
