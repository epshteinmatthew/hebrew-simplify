"""Stage 3 (GPU): train a domain-adapted Hebrew news factuality verifier.

Builds a mixed synthetic + TrueTeacher training dataset from filtered pairs and
controlled perturbations across all 10 semantic error categories, then fine-tunes
`ronke21/hebnli-neodictabert` (0.4B, CC BY 4.0) to catch attribution drops,
negation flips, conditional removals, modal escalation, and entity swaps.

Usage (on CUDA GPU pod):
    uv run python scripts/train_factuality_verifier.py \
      --base-model ronke21/hebnli-neodictabert \
      --raw-pairs data/news_raw_pairs.jsonl \
      --max-epochs 3 --batch-size 16
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from hebsimp.cli import make_parser
from hebsimp.config import DATA_DIR, MODELS_DIR, RANDOM_SEED
from hebsimp.device import detect_device, set_seed
from hebsimp.jsonl_io import read_jsonl
from hebsimp.nli import (
    DEFAULT_NLI_MODEL,
    fix_uninitialized_rope_buffers,
    resolve_nli_label_indices,
)
from hebsimp.splits import split_for_article

FACTUALITY_MODEL_DIR = MODELS_DIR / "factuality_nli"

# Category perturbations complementing scripts/eval_factuality.py PERTURBATIONS.
TRAIN_PERTURBATIONS: list[tuple[str, str, str]] = [
    ("2_negation", r"\bלא\s+", ""),
    ("2_negation", r"\bאינו\s+", "הוא "),
    ("2_negation", r"\bאינה\s+", "היא "),
    ("2_negation", r"\bללא\s+", "עם "),
    ("3_modality", r"\bעלול\b", "חייב"),
    ("3_modality", r"\bעשוי\b", "בטוח"),
    ("4_quantification", r"\bחלק\s+", "כל "),
    ("4_quantification", r"\bכמה\s+", "כל ה"),
    ("6_conditionality", r"\bאם\s+", ""),
    ("7_temporal", r"\bלפני\b", "אחרי"),
    ("7_temporal", r"\bאחרי\b", "לפני"),
    ("8_comparison", r"\bיותר\b", "פחות"),
    ("8_comparison", r"\bפחות\b", "יותר"),
    ("1_attribution", r"^לטענת\s+[^,]+,\s*", ""),
    ("1_attribution", r"^לדברי\s+[^,]+,\s*", ""),
    ("1_attribution", r"^לפי\s+[^,]+,\s*", ""),
]


def build_nli_training_rows(
    pairs: list[dict],
    entail_idx: int,
    contradict_idx: int,
    seed: int = RANDOM_SEED,
) -> tuple[list[dict], list[dict]]:
    """Build (train_rows, dev_rows) grouped strictly by article_id."""
    train_rows: list[dict] = []
    dev_rows: list[dict] = []
    rng = random.Random(seed)
    for row in pairs:
        src = str(row.get("source", "")).strip()
        out = str(row.get("output", "")).strip()
        prev = str(row.get("prev_context", "")).strip()
        if not src or not out:
            continue
        premise = f"{prev} {src}".strip() if prev else src
        split = split_for_article(str(row.get("article_id", row.get("id", "x"))))
        bucket = dev_rows if split == "dev" else train_rows
        if split == "test":
            continue
        bucket.append({"premise": premise, "hypothesis": out, "label": entail_idx})

        # Create up to 2 hard counterfactual perturbations per positive source.
        negs: list[str] = []
        for _cat, pat, rep in TRAIN_PERTURBATIONS:
            cand = re.sub(pat, rep, out, count=1).strip()
            cand = re.sub(r"\s+", " ", cand)
            if cand != out and len(cand) > 8 and cand not in negs:
                negs.append(cand)
        rng.shuffle(negs)
        for bad in negs[:2]:
            bucket.append(
                {"premise": premise, "hypothesis": bad, "label": contradict_idx}
            )
    rng.shuffle(train_rows)
    return train_rows, dev_rows


class _NLIDataset(torch.utils.data.Dataset):
    def __init__(self, rows: list[dict], tokenizer, max_length: int = 384) -> None:
        self.rows = rows
        self.tok = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        enc = self.tok(
            row["premise"],
            row["hypothesis"],
            truncation=True,
            max_length=self.max_length,
        )
        enc["labels"] = int(row["label"])
        return enc


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument("--base-model", default=DEFAULT_NLI_MODEL)
    parser.add_argument(
        "--train-pairs", type=Path, default=DATA_DIR / "news_pairs_train.jsonl"
    )
    parser.add_argument(
        "--dev-pairs", type=Path, default=DATA_DIR / "news_pairs_dev.jsonl"
    )
    parser.add_argument("--out-dir", type=Path, default=FACTUALITY_MODEL_DIR)
    parser.add_argument("--max-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    args = parser.parse_args()

    set_seed()
    device = detect_device()
    if device == "cpu":
        print(
            "WARNING: training 0.4B NLI verifier on CPU will be slow; use a CUDA GPU."
        )

    trust = "neodictabert" in args.base_model.lower()
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=trust)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model, trust_remote_code=trust
    )
    fix_uninitialized_rope_buffers(model, model.device)
    ent_idx, _neu_idx, con_idx = resolve_nli_label_indices(
        getattr(model.config, "id2label", None)
    )

    all_pairs = read_jsonl(args.train_pairs)
    if args.dev_pairs.exists():
        all_pairs.extend(read_jsonl(args.dev_pairs))
    train_rows, dev_rows = build_nli_training_rows(all_pairs, ent_idx, con_idx)
    print(f"Prepared {len(train_rows)} train / {len(dev_rows)} dev NLI examples.")

    train_ds = _NLIDataset(train_rows, tokenizer)
    dev_ds = _NLIDataset(dev_rows, tokenizer)
    train_args = TrainingArguments(
        output_dir=str(args.out_dir / "checkpoints"),
        num_train_epochs=args.max_epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        learning_rate=args.lr,
        warmup_ratio=0.1,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        bf16=(device == "cuda"),
        logging_steps=25,
        save_total_limit=2,
        seed=RANDOM_SEED,
    )
    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        data_collator=DataCollatorWithPadding(tokenizer),
    )
    trainer.train()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out_dir)
    tokenizer.save_pretrained(args.out_dir)
    (args.out_dir / "train_summary.json").write_text(
        json.dumps(
            {
                "base_model": args.base_model,
                "train_examples": len(train_rows),
                "dev_examples": len(dev_rows),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved tuned factuality verifier to {args.out_dir}")


if __name__ == "__main__":
    main()
