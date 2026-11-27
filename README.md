# hebrew-simplify

An offline, 100% open-weight Hebrew text and news simplifier for learners. It rewrites complex Hebrew into everyday vocabulary and shorter sentences across five proficiency levels (**A1**, **A2**, **B1**, **B2**, **C1**) while preserving names, numbers, tense, and meaning.

## What's inside

- **Local Demo & HTTP/SSE Server (`scripts/serve.py`, `src/hebsimp/server.py`):** Serves an interactive web UI (`http://127.0.0.1:8000` by default) and `/simplify` + `/simplify/stream` SSE API with a **Show changes** word-level diff toggle, **Simplify again** (Pass 2+), background warmup, SQLite caching, auto-detected GPU offload (`--gpu-layers`), and optional remote `vLLM`/`llama-server` backends (`--llm-url`, `--circ-url`).
- **Browser Extension (`extension/`):** Manifest V3 Chrome/Edge/Firefox extension for simplifying Hebrew web pages across `A1–C1` levels, explaining unfamiliar words via inline/parenthetical Hebrew circumlocution, and pointing at either local or HTTPS production servers.
- **Multi-Rung Validator & Decision Ladder (`src/hebsimp/validator.py`, `src/hebsimp/simplifier.py`):** Uses `dicta-il/dictabert-joint` morphology, frequency whitelists, `sentence-transformers/LaBSE` semantic similarity, and `dicta-il/dictabert` masked-word fallback so rewrites never silently drop people, numbers, or tense. Includes **Tier 0** structural factuality checks (attribution, negation, modality, quantifiers, causality, temporal/comparative, role-swap) and an optional **Tier 1** fine-tuned NLI verifier (`models/factuality_nli/`, auto-detected when present) that catches subtle meaning corruption missed by embedding similarity alone.
- **Two-Model Local Runtime (`models/`):**
  - **Pass 1 Student:** Distilled `DictaLM-3.0-1.7B-Instruct` (`Q4_K_M` GGUF, `models/news_student/hebsimp-news-q4_k_m.gguf`) fine-tuned on `A1–B2` pairs distilled from `Gemma-3-27B-it`.
  - **Circumlocution & Unpacking (`7B`):** `DictaLM-2.0-Instruct` (`Q4_K_M` GGUF, `models/circumlocution/dictalm2.0-instruct.Q4_K_M.gguf`) for Pass 2+ sentence unpacking and 1-word learner definitions (`התחייבנו` -> `לקחנו על עצמנו`).

## Setup & Model Download

Pre-trained models are hosted on Hugging Face at **[epshteinmatthew/hebrew-simplify](https://huggingface.co/epshteinmatthew/hebrew-simplify)**.

```bash
# 1. Install dependencies
uv sync                               # CPU build (default for local serving/testing)
uv sync --no-group cpu --group gpu    # or CUDA build (for GPU hosts)
uv pip install llama-cpp-python       # needed for local GGUF inference

# 2. Download models from Hugging Face into models/ and warm the validator cache
uv run python scripts/download_models.py
```

**Download options:**
- `uv run python scripts/download_models.py` — Downloads the Pass 1 student (`1.1 GB`), Tier 1 NLI factuality verifier (`1.4 GB`), 7B circumlocution model (`4.1 GB` from `dicta-il/dictalm2.0-instruct-GGUF`), and caches `dictabert-joint`, `dictabert`, and `LaBSE`.
- `uv run python scripts/download_models.py --minimal` — Downloads only the `1.1 GB` Pass 1 student GGUF and validator cache (skips the 7B circumlocution and NLI verifier models).
- `uv run python scripts/download_models.py --include-seq2seq` — Also downloads `models/best/` (`2.2 GB` fine-tuned `mT5-base` checkpoint for `--generator seq2seq`).
- Or download directly via the Hugging Face CLI:
  ```bash
  uv run hf download epshteinmatthew/hebrew-simplify --local-dir models
  uv run hf download dicta-il/dictalm2.0-instruct-GGUF dictalm2.0-instruct.Q4_K_M.gguf --local-dir models/circumlocution
  ```

## Quickstart

### 1. Web Demo & API Server (Local or Prod)

```bash
uv run python scripts/serve.py
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser:
- Choose a target level (`A1`–`C1`) and paste Hebrew text.
- Toggle **Show changes** to inspect inline word-level additions and removals.
- Click **Simplify again** to run Pass 2+ circumlocution unpacking on dense passages.
- Pass `--online` on first run if `dictabert-joint`, `dictabert`, or `LaBSE` are not yet in the local Hugging Face cache (`HF_HUB_OFFLINE=1` is enabled by default).
- For production deployment (Docker GPU container, `--gpu-layers -1`, `--llm-url` continuous-batching sidecar, `--api-key`, reverse proxy), see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#7-production-deployment).

### 2. Command-Line Simplifier

```bash
uv run python scripts/simplify.py --generator gguf --rungs --explain --text "<Hebrew sentence or paragraph>"
```

To test the morphology-checked `DictaBERT` word-swap fallback without any generator model:

```bash
uv run python scripts/simplify.py --generator none --explain --text "<Hebrew sentence>"
```

### 3. Browser Extension

Load the `extension/` directory as an unpacked extension (`chrome://extensions` in Chrome/Edge, or `about:debugging` temporary add-on in Firefox). By default it connects to `http://127.0.0.1:8000`; open **Server settings** in the popup to point it at a production URL and optional API key.

### 4. Tests & Linting

```bash
uv run pytest                         # fast unit tests
uv run pytest -m slow                 # tests that load real Hugging Face models
uv run ruff format --check && uv run ruff check
```

## Documentation

- **[How the code works (`docs/ARCHITECTURE.md`)](docs/ARCHITECTURE.md)** — Serving flow, validation rules, `A1–C1` proficiency rungs, circumlocution guards, browser extension architecture, open-weight distillation & training scripts, production deployment, and module index.
- **[Glossary (`docs/GLOSSARY.md`)](docs/GLOSSARY.md)** — Linguistics and Hebrew NLP concepts (prefixes, lemmas, construct chains, niqqud, LaBSE, SARI) referenced in module docstrings.

## Licenses & Attribution

This repository is licensed under the **[Apache License 2.0](LICENSE)**. Full attribution and modification notices for all base models are in **[`NOTICE`](NOTICE)**:

- **`DictaLM-3.0-1.7B-Instruct` & `DictaLM-2.0-Instruct` ([DICTA](https://dicta.org.il), Apache License 2.0):** `models/news_student/hebsimp-news-q4_k_m.gguf` is a modified derivative of [`dicta-il/DictaLM-3.0-1.7B-Instruct`](https://huggingface.co/dicta-il/DictaLM-3.0-1.7B-Instruct) (LoRA fine-tuned on multi-level `A1–B2` Hebrew simplification pairs and quantized to `Q4_K_M` GGUF). `models/circumlocution/dictalm2.0-instruct.Q4_K_M.gguf` is downloaded unmodified from [`dicta-il/dictalm2.0-instruct-GGUF`](https://huggingface.co/dicta-il/dictalm2.0-instruct-GGUF).
- **`NeoDictaBERT`, `DictaBERT` & `HebNLI-NeoDictaBERT` ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)):** `models/factuality_nli/` is a modified derivative of [`ronke21/hebnli-neodictabert`](https://huggingface.co/ronke21/hebnli-neodictabert) (built on [`dicta-il/neodictabert`](https://huggingface.co/dicta-il/neodictabert) by DICTA), further fine-tuned on 7,080 Hebrew simplification factuality NLI pairs and distributed under CC BY 4.0. Runtime morphological analysis and masked-LM fallback use unmodified [`dicta-il/dictabert-joint`](https://huggingface.co/dicta-il/dictabert-joint) and [`dicta-il/dictabert`](https://huggingface.co/dicta-il/dictabert) (CC BY 4.0).
- **Gemma Distillation Notice:** Training pairs for `models/news_student/` were distilled from `google/gemma-3-27b-it`. Gemma is provided under and subject to the [Gemma Terms of Use](https://ai.google.dev/gemma/terms) and the [Gemma Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy).
