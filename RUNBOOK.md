# GPU runbook (for Matthew)

Part 2 of [PLAN_FINAL.md](PLAN_FINAL.md), with every command checked
against the scripts' real `--help` and run in rehearsal mode
(`scripts/rehearse.py`, including from a fresh clone). Values the plan left
as "(fill in)" are filled in from measurements or documentation.

## Before the GPU session

Claude Code has already built the dataset and `gpu_bundle.tar.gz`. GPU
time is the scarce thing, so spend an hour checking the data first:

1. Read `reports/BUILD_REPORT.md`: the spend, the decisions made for
   you, the self-audit, and the list of things never run for real.
2. Read `prompts/fewshot.jsonl`. If the examples are not the style you
   want, the whole dataset inherits that.
3. Fill in `reports/audit_sample.csv` (300 pairs, y/n in three columns;
   even 100 is useful), then:

   ```bash
   uv run python scripts/05_filter_pairs.py --summarize-audit
   ```

   If an error rate is above 10%, do not train yet. Tell Claude Code
   what is wrong. A threshold change is free (re-filter); a prompt or
   few-shot change means regenerating, which costs credits again.
4. Optional: fill the `simple` column of `data/gold_sources.csv` (200
   sentences) by hand. It adds SARI scores. It can also be done after
   the session; partly filled is fine.
5. If you changed anything in `data/` or `prompts/`:

   ```bash
   uv run python scripts/pack_for_gpu.py --force
   ```

## The GPU session

Training comes first because it is the essential job; the local LLM
comparison is last and optional.

**What to book**

- **Training needs about 16 GB of GPU memory** (mT5-base, batch 16,
  128-token inputs; an estimate that G3 confirms). A 24 GB GPU is
  comfortable.
- **The local LLM (G7)** is DictaLM 3.0, 12.3 billion parameters: about
  30 GB of GPU memory at full precision (bf16), about 9 GB with
  `--llm-4bit`. On a 24 GB GPU, use `--llm-4bit`. G2 tells you which.
- **Disk: about 35 GB free** for training (10 checkpoints of 2.3 GB,
  optimizer state for the newest, and about 7 GB of models), **about
  60 GB** if you also run the local LLM (a 25 GB download).
- Time: plan for a half day. G4 prints a training-time projection within
  the first few minutes.
- Internet access, to download models from Hugging Face. None of the
  models needs a login (checked 2026-11-21).

### G1. Set up

```bash
git clone <repo-url> hebrew-simplify && cd hebrew-simplify
curl -LsSf https://astral.sh/uv/install.sh | sh     # if uv is missing
uv sync --no-group cpu --group gpu
export UV_NO_SYNC=1     # keep later `uv run`s from switching back to CPU torch
tar -xzf /path/to/gpu_bundle.tar.gz
tmux new -s simp        # so a dropped connection does not kill a run
```

`--group gpu` installs the CUDA 13.2 build of torch and bitsandbytes (for
`--llm-4bit`). It needs an NVIDIA driver of version 580 or newer;
`nvidia-smi` shows the driver. A plain `uv sync` installs the CPU build,
which is the default for laptops. `UV_NO_SYNC=1` must be set in every new
shell on the GPU machine (inside tmux too), or the next `uv run` reinstalls
CPU torch. If a model ever needs a Hugging Face login:
`uv run huggingface-cli login`.

### G2. Check the machine

```bash
uv run python scripts/gpu_1_check.py
```

Every line should say PASS (SKIP lines are informational). Note whether
the local LLM needs `--llm-4bit`.

### G3. Sanity run (about 5–10 minutes)

```bash
uv run python scripts/gpu_2_train.py --sanity
```

**Good:** final loss near zero and most of the 100 targets reproduced
(it prints PASS). **Bad:** NaN loss, or loss stuck high (it prints FAIL).
Do not start the full run; save the output and take it to Claude Code.

### G4. Train (the long one)

```bash
uv run python scripts/gpu_2_train.py --run-name main
```

- After 100 steps it prints the projected total time. If that is
  longer than your session, stop it (Ctrl-C) and rerun with
  `--max-epochs 5` (with a new `--run-name`, or delete `models/main/`).
- If interrupted, rerun the same command with `--resume`.
- Dev loss should fall for the first few epochs. Early stopping ends the
  run on its own (2 epochs without improvement).

### G5. Pick the checkpoint (about 10–20 minutes)

```bash
uv run python scripts/gpu_3_pick_checkpoint.py --run-name main
```

It copies the checkpoint with the best validator pass rate to
`models/best/` and explains the choice in `models/best/CHOSEN.md`.

### G6. Evaluate the fallback and the trained model

```bash
uv run python scripts/gpu_4_eval_fallback.py
uv run python scripts/gpu_5_evaluate.py \
    --systems copy fallback_only seq2seq_only seq2seq_hybrid teacher \
    --report reports/eval_seq2seq.md
uv run python scripts/simplify.py --generator seq2seq --explain --text "<a Hebrew sentence>"
```

### G7. Optional: compare against the local LLM

Only if time remains. Add `--llm-4bit` if G2 said so.

```bash
uv run python scripts/gpu_5_evaluate.py \
    --systems llm_only llm_hybrid \
    --report reports/eval_llm.md
```

This is the first time this code meets the real model (it has only run
against a fake). If it fails, skip it; nothing else depends on it. The
model is a hybrid Mamba/attention design: if loading complains about
missing `mamba_ssm` kernels, try `uv pip install mamba-ssm causal-conv1d`,
or skip G7.

### G8. Pack up

```bash
uv run python scripts/pack_results.py
```

Copy `results_bundle.tar.gz` off the machine **before the session ends**.
The model alone is over 2 GB.

**If time runs out:** the minimum useful result is G4 + G5 + G8. G6 and
G7 can be rerun in a later session.

## After the session: back on your machine

```bash
tar -xzf results_bundle.tar.gz
uv run python scripts/simplify.py --generator seq2seq --explain --text "<a Hebrew sentence>"
uv run python scripts/gpu_5_evaluate.py --rescore      # if the gold set was added later
uv run python scripts/summarize_results.py
```

Fill in `reports/human_rating.csv` (1–5 in each of the three columns;
the system behind each row is hidden in `reports/human_rating_key.csv`),
then:

```bash
uv run python scripts/gpu_5_evaluate.py --summarize-ratings
uv run python scripts/summarize_results.py --force
```

`reports/SUMMARY.md` is the result: which generator is better, where the
hybrid fails, and examples.

**Improving it.** Change one thing at a time and re-measure on dev, never
on test or gold:

- **Validator too strict or loose** → adjust a threshold, rerun
  `05_filter_pairs.py --force` and `gpu_5_evaluate.py --rescore`. CPU only.
- **Fallback damages meaning or grammar** → tighten
  `candidate_is_acceptable` in `src/hebsimp/substitutor.py`. CPU only.
  (Known today: even with the word-meaning check, about one swap in five
  is a related but different word; see the build report.)
- **Model keeps hard words or drifts in meaning** → fix the prompt or
  the data filter, regenerate the affected data, retrain (another GPU
  session). Batch such changes so one session covers several.
