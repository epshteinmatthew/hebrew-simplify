"""Track 2 Step 4: LoRA fine-tune DictaLM-3.0-1.7B-Instruct on news+wiki pairs.

Runs on a Vast.ai GPU (needs `peft` installed). Masks prompt tokens with -100
so cross-entropy loss is computed only on the simplified Hebrew output, saves
LoRA checkpoints per epoch, merges the best checkpoint into models/news_student/merged/,
and optionally converts/quantizes to Q4_K_M GGUF via llama.cpp.

Usage:
    uv run python scripts/news_4_train_student.py [--max-epochs 4] [--batch-size 8]
    uv run python scripts/news_4_train_student.py --sanity
    uv run python scripts/news_4_train_student.py --export-gguf /opt/llama.cpp
"""

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from hebsimp.cli import make_parser, print_mode
from hebsimp.config import (
    DATA_DIR,
    NEWS_STUDENT_MODEL,
    NEWS_STUDENT_OUTPUT_DIR,
    RANDOM_SEED,
)
from hebsimp.device import set_seed
from hebsimp.jsonl_io import read_jsonl
from hebsimp.news_pipeline import format_student_sft_messages

MAX_SEQ_LEN = 384


def _extract_token_ids(encoded) -> list[int]:
    """Unwrap transformers apply_chat_template outputs (list or BatchEncoding)."""
    ids = encoded["input_ids"] if hasattr(encoded, "keys") else list(encoded)
    if ids and isinstance(ids[0], list):
        return list(ids[0])
    return list(ids)


def encode_sft_example(row: dict, tokenizer) -> dict:
    messages = format_student_sft_messages(
        row["source"], row["output"], level=row.get("level", "intermediate")
    )
    prompt_ids = _extract_token_ids(
        tokenizer.apply_chat_template(
            messages[:-1], add_generation_prompt=True, tokenize=True
        )
    )
    full_ids = _extract_token_ids(
        tokenizer.apply_chat_template(
            messages, add_generation_prompt=False, tokenize=True
        )
    )
    if len(full_ids) > MAX_SEQ_LEN:
        full_ids = full_ids[:MAX_SEQ_LEN]
    prompt_len = min(len(prompt_ids), len(full_ids))
    labels = [-100] * prompt_len + full_ids[prompt_len:]
    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
    }


def export_gguf(merged_dir: Path, llama_cpp_dir: Path, out_gguf: Path) -> None:
    fp16_gguf = out_gguf.with_name("hebsimp-news-f16.gguf")
    convert_script = llama_cpp_dir / "convert_hf_to_gguf.py"
    quantize_bin = llama_cpp_dir / "build" / "bin" / "llama-quantize"
    if not convert_script.exists():
        raise FileNotFoundError(f"Missing {convert_script}")
    subprocess.run(
        [
            sys.executable,
            str(convert_script),
            str(merged_dir),
            "--outfile",
            str(fp16_gguf),
        ],
        check=True,
    )
    if quantize_bin.exists():
        subprocess.run(
            [str(quantize_bin), str(fp16_gguf), str(out_gguf), "Q4_K_M"],
            check=True,
        )
        fp16_gguf.unlink(missing_ok=True)
        print(f"Wrote quantized GGUF: {out_gguf}")
    else:
        print(f"Wrote fp16 GGUF: {fp16_gguf} (llama-quantize not found for Q4_K_M)")


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=NEWS_STUDENT_OUTPUT_DIR)
    parser.add_argument("--base-model", default=NEWS_STUDENT_MODEL)
    parser.add_argument("--max-epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--sanity", action="store_true")
    parser.add_argument(
        "--max-per-level",
        type=int,
        help="cap training rows per <level> to keep multi-level SFT balanced",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--export-gguf", type=Path, help="path to cloned llama.cpp repo"
    )
    args = parser.parse_args()
    print_mode()
    set_seed()

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        EarlyStoppingCallback,
        Trainer,
        TrainingArguments,
    )

    train_rows = read_jsonl(args.data_dir / "news_pairs_train.jsonl")
    dev_rows = read_jsonl(args.data_dir / "news_pairs_dev.jsonl")
    if args.max_per_level:
        seen_by_level: Counter[str] = Counter()
        balanced: list[dict] = []
        for row in train_rows:
            lv = row.get("level", "intermediate")
            if seen_by_level[lv] < args.max_per_level:
                balanced.append(row)
                seen_by_level[lv] += 1
        train_rows = balanced
    if args.sanity:
        train_rows = train_rows[:100]
        dev_rows = dev_rows[:30]
        args.max_epochs = 10
    trained_levels = sorted(
        {str(r.get("level", "intermediate")).lower() for r in train_rows}
    )
    level_counts = dict(Counter(r.get("level", "intermediate") for r in train_rows))
    print(f"Train rows by level: {level_counts}")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    train_ds = Dataset.from_list([encode_sft_example(r, tokenizer) for r in train_rows])
    dev_ds = Dataset.from_list([encode_sft_example(r, tokenizer) for r in dev_rows])

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, dtype=torch.bfloat16, device_map="auto"
    )
    lora = LoraConfig(
        task_type="CAUSAL_LM",
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    ckpt_dir = args.output_dir / "checkpoints"
    train_args = TrainingArguments(
        output_dir=str(ckpt_dir),
        num_train_epochs=args.max_epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=2,
        learning_rate=args.lr,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=20,
        report_to="none",
        seed=RANDOM_SEED,
    )
    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8),
        callbacks=[] if args.sanity else [EarlyStoppingCallback(2)],
    )
    trainer.train(resume_from_checkpoint=args.resume or None)

    merged_dir = args.output_dir / "merged"
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged = model.merge_and_unload()
    merged.save_pretrained(merged_dir)
    tokenizer.save_pretrained(merged_dir)
    meta = {"base_model": args.base_model, "levels": trained_levels}
    meta_json = json.dumps(meta, ensure_ascii=False, indent=2) + "\n"
    (merged_dir / "model_meta.json").write_text(meta_json, encoding="utf-8")
    (args.output_dir / "model_meta.json").write_text(meta_json, encoding="utf-8")
    print(f"Saved merged student model to {merged_dir} (levels={trained_levels})")

    if args.export_gguf:
        gguf_out = args.output_dir / "hebsimp-news-q4_k_m.gguf"
        export_gguf(merged_dir, args.export_gguf, gguf_out)


if __name__ == "__main__":
    main()
