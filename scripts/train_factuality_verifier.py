"""Stage 3 (GPU): train a domain-adapted Hebrew news factuality verifier.

Builds a mixed dataset from filtered Hebrew news/Wikipedia pairs, controlled
counterfactual perturbations across all 10 semantic error categories (attribution,
negation, modality, quantification, causality, conditionality, temporal order,
comparisons, entity role swaps, and critical omissions), valid paraphrase hard
positives, and optional HebNLI replay examples to prevent catastrophic forgetting.

Fine-tunes `ronke21/hebnli-neodictabert` (0.4B, CC BY 4.0) into
`models/factuality_nli/`.

Usage (on CUDA GPU pod):
    uv run python scripts/train_factuality_verifier.py \
      --base-model ronke21/hebnli-neodictabert \
      --max-epochs 3 --batch-size 16
"""

from __future__ import annotations

import inspect
import json
import random
import re
import shutil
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

# Regex counterfactuals targeting categories #1-#8 & #10.
TRAIN_PERTURBATIONS: list[tuple[str, str, str]] = [
    ("1_attribution", r"^לטענת\s+[^,]+,\s*", ""),
    ("1_attribution", r"^לדברי\s+[^,]+,\s*", ""),
    ("1_attribution", r"^לפי\s+[^,]+,\s*", ""),
    (
        "1_attribution",
        r"^[^.!?\n]{2,45}?\s+(?:טען|טענה|האשים|האשימה|דיווח|מסר|הכחיש|אמר|אמרה)\s+(?:כי|ש)",
        "",
    ),
    ("2_negation", r"\bלא\s+", ""),
    ("2_negation", r"\bאינו\s+", "הוא "),
    ("2_negation", r"\bאינה\s+", "היא "),
    ("2_negation", r"\bללא\s+", "עם "),
    ("2_negation", r"\bמבלי\s+", "תוך כדי "),
    ("3_modality", r"\bעלול\b", "חייב"),
    ("3_modality", r"\bעלולה\b", "חייבת"),
    ("3_modality", r"\bעשוי\b", "בטוח"),
    ("3_modality", r"\bעשויה\b", "בוודאות"),
    ("3_modality", r"\bייתכן\s+(?:ש|כי)\s*", "בוודאות "),
    ("4_quantification", r"\bחלק\s+מ", "כל "),
    ("4_quantification", r"\bכמה\s+", "כל ה"),
    ("4_quantification", r"\bרוב\s+", "מיעוט "),
    ("5_causality", r"\s+ואז\s+", " בגלל ש"),
    ("5_causality", r"\s+ולאחר מכן\s+", " בגלל ש"),
    ("5_causality", r"\bבגלל\s+ש", "למרות ש"),
    ("5_causality", r"\bמכיוון\s+ש", "למרות ש"),
    ("6_conditionality", r"\bאם\s+", ""),
    ("6_conditionality", r"\bבתנאי\s+ש", "ללא תנאי ש"),
    ("7_temporal", r"\bלפני\b", "אחרי"),
    ("7_temporal", r"\bאחרי\b", "לפני"),
    ("7_temporal", r"\bלאחר\b", "לפני"),
    ("8_comparison", r"\bיותר\b", "פחות"),
    ("8_comparison", r"\bפחות\b", "יותר"),
    ("8_comparison", r"\bגבוה\b", "נמוך"),
    ("8_comparison", r"\bנמוך\b", "גבוה"),
    ("10_omission", r",\s*(?:אך|אבל|למרות|פרט ל)[^.!?]{12,}([.!?]?)$", r"\1"),
]

# Lexical paraphrases that MUST remain entailed (hard positives to suppress FRR).
HARD_POSITIVE_REWRITES: list[tuple[str, str]] = [
    (r"^לדברי\s+", "לפי "),
    (r"^לטענת\s+", "לפי "),
    (r"\bעלול\b", "יכול"),
    (r"\bעלולה\b", "יכולה"),
    (r"\bעשוי\b", "יכול"),
    (r"\bמכיוון\s+ש", "כי "),
    (r"\bמאחר\s+ש", "בגלל ש"),
]


def _swap_causal_clauses(text: str) -> str | None:
    """Invert 'A בגלל ש-B' -> 'B בגלל ש-A' or 'בגלל X, Y' -> 'בגלל Y, X'."""
    m = re.match(r"^([^.!?]{8,60})\s+(בגלל ש|כי)\s+([^.!?]{8,60})([.!?]?)$", text)
    if m:
        left, conn, right, end = m.groups()
        return f"{right.strip()} {conn}{left.strip()}{end}"
    return None


def _swap_et_entities(text: str) -> str | None:
    """Swap two 1-2 word noun phrases around 'את' to create #9 role-swap negatives."""
    m = re.match(
        r"^([\u0590-\u05ff\"׳״]{2,18})\s+([\u0590-\u05ff]{2,15})\s+את\s+([\u0590-\u05ff\"׳״]{2,18})(.*)$",
        text,
    )
    if not m:
        return None
    subj, verb, obj, tail = m.groups()
    if subj == obj or obj.startswith(("כל", "הרבה", "זה")):
        return None
    return f"{obj} {verb} את {subj}{tail}"


def build_nli_training_rows(
    pairs: list[dict],
    entail_idx: int,
    neutral_idx: int,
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
        for pat, rep in HARD_POSITIVE_REWRITES:
            pos_var = re.sub(r"\s+", " ", re.sub(pat, rep, out, count=1)).strip()
            if pos_var != out and len(pos_var) > 10:
                bucket.append(
                    {"premise": premise, "hypothesis": pos_var, "label": entail_idx}
                )
                break

        # Collect diverse factual counterfactuals per source.
        negs: list[tuple[str, int]] = []
        for cat, pat, rep in TRAIN_PERTURBATIONS:
            cand = re.sub(pat, rep, out, count=1).strip()
            cand = re.sub(r"\s+", " ", cand)
            if cand != out and len(cand) > 8:
                # Attribution drops & omissions are unentailed (neutral/contradict);
                # polarity/modal/temporal/comparison/causal swaps contradict source.
                lbl = (
                    neutral_idx
                    if cat in ("1_attribution", "6_conditionality", "10_omission")
                    else contradict_idx
                )
                negs.append((cand, lbl))
        for special_fn in (_swap_causal_clauses, _swap_et_entities):
            special = special_fn(out)
            if special and special != out:
                negs.append((special, contradict_idx))
        # Deduplicate hypotheses while sampling up to 3 varied errors.
        seen_h: set[str] = set()
        unique_negs: list[tuple[str, int]] = []
        for cand, lbl in negs:
            if cand not in seen_h:
                seen_h.add(cand)
                unique_negs.append((cand, lbl))
        rng.shuffle(unique_negs)
        for bad, lbl in unique_negs[:3]:
            bucket.append({"premise": premise, "hypothesis": bad, "label": lbl})

    rng.shuffle(train_rows)
    return train_rows, dev_rows


def load_hebnli_replay(
    limit: int,
    entail_idx: int,
    neutral_idx: int,
    contradict_idx: int,
    seed: int = RANDOM_SEED,
) -> list[dict]:
    """Stream general HebNLI pairs so domain fine-tuning preserves calibration."""
    if limit <= 0:
        return []
    from datasets import load_dataset

    ds = load_dataset("HebArabNlpProject/HebNLI", split="train", streaming=True)
    label_map = {
        0: entail_idx,
        1: neutral_idx,
        2: contradict_idx,
        "entailment": entail_idx,
        "neutral": neutral_idx,
        "contradiction": contradict_idx,
        "היסק": entail_idx,
        "ניטרלי": neutral_idx,
        "סתירה": contradict_idx,
    }
    rows: list[dict] = []
    for row in ds.shuffle(seed=seed, buffer_size=10_000):
        p = str(row.get("translation1") or row.get("premise") or "").strip()
        h = str(row.get("translation2") or row.get("hypothesis") or "").strip()
        raw_lbl = row.get("original_label") or row.get("label")
        if raw_lbl is None or not p or not h:
            continue
        mapped = label_map.get(raw_lbl)
        if mapped is None:
            continue
        rows.append({"premise": p, "hypothesis": h, "label": int(mapped)})
        if len(rows) >= limit:
            break
    return rows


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
    parser.add_argument(
        "--hebnli-replay",
        type=int,
        default=3000,
        help="HebNLI replay examples to prevent catastrophic forgetting (0 to disable)",
    )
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
    # NeoBERTConfig stores RoPE table length as `max_length`, which triggers a
    # false-positive GenerationConfig check in transformers v5 save_pretrained().
    # Patch the class rather than setting an instance attribute on `model.config`
    # so `model.config.__dict__` stays JSON-serializable.
    config_cls = type(model.config)
    if hasattr(config_cls, "_get_generation_parameters"):
        config_cls._get_generation_parameters = lambda _self: {}
    ent_idx, neu_idx, con_idx = resolve_nli_label_indices(
        getattr(model.config, "id2label", None)
    )

    train_pairs = read_jsonl(args.train_pairs)
    train_rows, _ = build_nli_training_rows(train_pairs, ent_idx, neu_idx, con_idx)
    dev_pairs = read_jsonl(args.dev_pairs) if args.dev_pairs.exists() else []
    _, dev_rows = build_nli_training_rows(dev_pairs, ent_idx, neu_idx, con_idx)
    if args.hebnli_replay > 0:
        try:
            replay = load_hebnli_replay(args.hebnli_replay, ent_idx, neu_idx, con_idx)
            train_rows.extend(replay)
            random.Random(RANDOM_SEED).shuffle(train_rows)
            print(f"Mixed {len(replay)} HebNLI replay examples.")
        except Exception as err:
            print(f"Skipping HebNLI replay ({err}).")
    print(f"Prepared {len(train_rows)} train / {len(dev_rows)} dev NLI examples.")

    train_ds = _NLIDataset(train_rows, tokenizer)
    dev_ds = _NLIDataset(dev_rows, tokenizer) if dev_rows else None
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    train_args = TrainingArguments(
        output_dir=str(args.out_dir / "checkpoints"),
        num_train_epochs=args.max_epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        learning_rate=args.lr,
        warmup_steps=50,
        eval_strategy="epoch" if dev_ds else "no",
        save_strategy="epoch" if dev_ds else "no",
        load_best_model_at_end=bool(dev_ds),
        metric_for_best_model="eval_loss" if dev_ds else None,
        greater_is_better=False,
        bf16=use_bf16,
        logging_steps=25,
        save_total_limit=2,
        report_to="none",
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
    src_mod_file = Path(inspect.getfile(model.__class__))
    if "transformers_modules" in str(src_mod_file) and src_mod_file.exists():
        shutil.copy2(src_mod_file, args.out_dir / src_mod_file.name)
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
