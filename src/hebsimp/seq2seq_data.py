"""Turn the valid pairs into training examples for the sequence-to-sequence model.

Input text is the source sentence and target text is the simple rewrite,
with no task prefix. A pair longer than MAX_SOURCE_TOKENS or
MAX_TARGET_TOKENS is dropped when loading, never truncated, because a cut
target would teach the model to stop mid-sentence.

Example:
    pairs = load_pairs("train")
    kept, dropped = drop_long_pairs(pairs, tokenizer)
    report_token_lengths(pairs, tokenizer)
    ->  {"source": {"p50": 31, "p95": 62, "p99": 77, "max": 104}, "target": {...}}
"""

import math
from pathlib import Path
from typing import Any

from hebsimp.config import (
    DATA_DIR,
    MAX_DROPPED_SHARE,
    MAX_SOURCE_TOKENS,
    MAX_TARGET_TOKENS,
    REHEARSAL,
    REHEARSAL_TRAIN_PAIRS,
)
from hebsimp.jsonl_io import read_jsonl

PERCENTILES = (50, 95, 99)
REJECTED_FILE_NAME = "pairs_rejected.jsonl"


def split_file(split: str, data_dir: Path = DATA_DIR) -> Path:
    return data_dir / f"pairs_{split}.jsonl"


def load_pairs(split: str, data_dir: Path = DATA_DIR) -> list[dict]:
    """Return the valid pairs of one split, each with "source" and "output"."""
    path = split_file(split, data_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run scripts/05_filter_pairs.py, or unpack "
            "gpu_bundle.tar.gz in the repository folder."
        )
    pairs = read_jsonl(path)
    if REHEARSAL:
        pairs = rehearsal_top_up(pairs, split, data_dir)
    return pairs


def rehearsal_top_up(pairs: list[dict], split: str, data_dir: Path) -> list[dict]:
    """In rehearsal only, add rejected pairs of the split until there are enough."""
    if len(pairs) >= REHEARSAL_TRAIN_PAIRS:
        return pairs
    extra = []
    for pair in read_jsonl(data_dir / REJECTED_FILE_NAME):
        if pair["split"] == split and pair["output"]:
            extra.append(pair)
    needed = REHEARSAL_TRAIN_PAIRS - len(pairs)
    print(
        f"REHEARSAL: only {len(pairs)} valid {split} pairs; adding "
        f"{min(needed, len(extra))} rejected ones (rehearsal only)."
    )
    return pairs + extra[:needed]


def token_counts(texts: list[str], tokenizer: Any) -> list[int]:
    """Return the number of tokens of each text, special tokens included."""
    encoded = tokenizer(texts, add_special_tokens=True)
    return [len(ids) for ids in encoded["input_ids"]]


def percentile(sorted_values: list[int], percent: int) -> int:
    """Return the value below which percent% of the values fall (nearest rank)."""
    rank = math.ceil(percent / 100 * len(sorted_values))
    return sorted_values[max(rank, 1) - 1]


def length_summary(counts: list[int]) -> dict[str, int]:
    ordered = sorted(counts)
    summary = {f"p{percent}": percentile(ordered, percent) for percent in PERCENTILES}
    summary["max"] = ordered[-1]
    return summary


def report_token_lengths(pairs: list[dict], tokenizer: Any) -> dict[str, dict]:
    """Return the 50th, 95th, 99th percentile and maximum token lengths."""
    sources = token_counts([pair["source"] for pair in pairs], tokenizer)
    targets = token_counts([pair["output"] for pair in pairs], tokenizer)
    return {"source": length_summary(sources), "target": length_summary(targets)}


def round_up_to_multiple(value: int, multiple: int = 8) -> int:
    return math.ceil(value / multiple) * multiple


def drop_long_pairs(pairs: list[dict], tokenizer: Any) -> tuple[list[dict], int]:
    """Return the pairs within the token limits, and how many were dropped."""
    sources = token_counts([pair["source"] for pair in pairs], tokenizer)
    targets = token_counts([pair["output"] for pair in pairs], tokenizer)
    kept = []
    for pair, source_length, target_length in zip(pairs, sources, targets, strict=True):
        if source_length <= MAX_SOURCE_TOKENS and target_length <= MAX_TARGET_TOKENS:
            kept.append(pair)
    dropped = len(pairs) - len(kept)
    print(f"Dropped {dropped:,} of {len(pairs):,} pairs over the token limits.")
    if pairs and dropped / len(pairs) > MAX_DROPPED_SHARE:
        print(
            f"WARNING: more than {MAX_DROPPED_SHARE:.0%} dropped; raise "
            "MAX_SOURCE_TOKENS / MAX_TARGET_TOKENS in config.py."
        )
    return kept, dropped


def tokenize_pairs(pairs: list[dict], tokenizer: Any) -> list[dict]:
    """Return model inputs: input_ids and attention_mask from the source, labels
    from the target. Padding is left to the data collator."""
    sources = [pair["source"] for pair in pairs]
    targets = [pair["output"] for pair in pairs]
    model_inputs = tokenizer(sources, text_target=targets)
    examples = []
    for index in range(len(pairs)):
        examples.append(
            {
                "input_ids": model_inputs["input_ids"][index],
                "attention_mask": model_inputs["attention_mask"][index],
                "labels": model_inputs["labels"][index],
            }
        )
    return examples
