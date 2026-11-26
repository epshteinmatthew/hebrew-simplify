# Hebrew News Simplifier Runbook (Track 2 — 100% Open-Weight, Zero APIs)

Builds a mixed Hebrew news + Wikipedia dataset using open corpora, generates
silver simplifications with open-weight `DictaLM-3.0-Nemotron-12B-Instruct` on
Vast.ai, filters with strict anti-omission checks, and LoRA fine-tunes
`DictaLM-3.0-1.7B-Instruct` → `Q4_K_M` GGUF (~1.1 GB) for offline CPU reading.

## 1. Local preparation (on your laptop, $0)

Optional: drop any raw `.txt` Hebrew news articles you want included into
`data/news_raw/` (first line = title, remaining lines = body).

Collect ~9,000 news sentences (with `prev_context`) + ~6,000 Wikipedia sentences:

```bash
uv run python scripts/news_1_collect.py --news-count 9000 --wiki-count 6000
```

## 2. Vast.ai GPU session

**What to rent:**
- **GPU:** `1x RTX 5000 Ada` (**32 GB VRAM**, ~$0.38–$0.45/hr) or `1x L40S` / `RTX PRO 5000` (**48 GB VRAM**)
- **Disk:** `100 GB`
- **CUDA:** `13.2` (or adjust `cu132` in `pyproject.toml`), **Region:** US/EU (not China), **Network:** ≥ 500 Mbps

**Upload code + `data/news_sources.jsonl` + `data/lemma_counts.tsv` + `data/whitelist.txt`:**

```bash
rsync -avz -e "ssh -p <PORT>" \
  --exclude '.venv' --exclude '.env' --exclude 'rehearsal' \
  --exclude 'data' --exclude 'models' --exclude '*.tar.gz' --exclude 'logs' \
  /home/matthew/Documents/hebrew-simplify/ root@<HOST>:/root/hebrew-simplify/

scp -P <PORT> \
  data/news_sources.jsonl data/lemma_counts.tsv data/whitelist.txt \
  root@<HOST>:/root/hebrew-simplify/data/
```

**On the Vast.ai pod:**

```bash
cd /root/hebrew-simplify
uv sync --no-group cpu --group gpu
export UV_NO_SYNC=1
uv pip install peft

tmux new -s news
export UV_NO_SYNC=1

# N2: Generate silver pairs with open-weight DictaLM-3.0-12B-Instruct (bf16)
uv run python scripts/news_2_generate.py --batch-size 16

# N3: Strict anti-omission filter (min length 0.70, no new pronouns, noun retention >= 0.75)
uv run python scripts/news_3_filter.py

# N4: Sanity test, then LoRA fine-tune DictaLM-3.0-1.7B-Instruct
uv run python scripts/news_4_train_student.py --sanity
uv run python scripts/news_4_train_student.py --max-epochs 4

# Optional: convert & quantize to ~1.1 GB Q4_K_M GGUF right on the pod
git clone --depth 1 https://github.com/ggml-org/llama.cpp /opt/llama.cpp
cmake -B /opt/llama.cpp/build /opt/llama.cpp && cmake --build /opt/llama.cpp/build --target llama-quantize -j
uv pip install gguf
python3 /opt/llama.cpp/convert_hf_to_gguf.py models/news_student/merged --outfile models/news_student/hebsimp-news-f16.gguf
/opt/llama.cpp/build/bin/llama-quantize models/news_student/hebsimp-news-f16.gguf models/news_student/hebsimp-news-q4_k_m.gguf Q4_K_M
```

**Download the GGUF back to your laptop and DESTROY the pod:**

```bash
mkdir -p models/news_student
scp -P <PORT> \
  root@<HOST>:/root/hebrew-simplify/models/news_student/hebsimp-news-q4_k_m.gguf \
  models/news_student/
```

## 3. Run 100% offline on your laptop

Install `llama-cpp-python` locally once (`uv pip install llama-cpp-python`), then:

```bash
uv run python scripts/simplify.py --generator gguf --rungs --explain --text "<Hebrew news paragraph>"
```
