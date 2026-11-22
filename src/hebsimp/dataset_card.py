"""Write data/DATASET.md from the data itself, so no number in it is typed.

Example:
    dataset_card(valid, rejected, splits, "claude-...", "ab12...", LENGTH_BUCKETS)
    ->  "# Hebrew simplification pairs\\n\\n..."
"""

import math
from dataclasses import dataclass

from hebsimp import config
from hebsimp.pair_filter import rejection_histogram
from hebsimp.sources import bucket_index

# Thresholds listed in the card, by config name.
THRESHOLD_NAMES = (
    "WHITELIST_SIZE",
    "SOURCE_MIN_WORDS",
    "SOURCE_MAX_WORDS",
    "MIN_HEBREW_LETTER_RATIO",
    "MAX_SENTENCES_PER_ARTICLE",
    "SIMPLE_MAX_WORDS_PER_SENTENCE",
    "SIMPLE_MAX_SENTENCES",
    "MIN_SIMILARITY",
    "MAX_LENGTH_RATIO",
    "GENERATION_MAX_TOKENS",
    "GENERATION_EFFORT",
    "MAX_AUDIT_ERROR_RATE",
)


@dataclass(frozen=True)
class GenerationInfo:
    """How the pairs were generated, for the card."""

    model: str
    variant: str
    prompt_sha256: str
    source_count: int


def split_table(splits: dict[str, list[dict]], buckets: tuple) -> list[str]:
    """Return a markdown table: one row per split, one column per bucket."""
    header = "| split | " + " | ".join(f"{low}-{high} words" for low, high in buckets)
    lines = [header + " | total |", "|---" * (len(buckets) + 2) + "|"]
    for name, pairs in splits.items():
        counts = [0] * len(buckets)
        for pair in pairs:
            counts[bucket_index(pair["n_words"])] += 1
        cells = " | ".join(f"{count:,}" for count in counts)
        lines.append(f"| {name} | {cells} | {len(pairs):,} |")
    return lines


def shortfall_lines(valid_count: int, generated_count: int) -> list[str]:
    """Return how many more sources MIN_VALID_PAIRS needs, at the observed rate."""
    missing = config.MIN_VALID_PAIRS - valid_count
    if missing <= 0:
        return [f"At least `MIN_VALID_PAIRS` ({config.MIN_VALID_PAIRS:,}) pairs."]
    pass_rate = valid_count / generated_count
    needed = math.ceil(missing / pass_rate)
    return [
        f"{missing:,} pairs short of `MIN_VALID_PAIRS` "
        f"({config.MIN_VALID_PAIRS:,}). At the observed pass rate of "
        f"{pass_rate:.1%}, about {needed:,} more sources would be needed.",
    ]


def dataset_card(
    valid: list[dict],
    rejected: list[dict],
    splits: dict[str, list[dict]],
    generation: GenerationInfo,
    buckets: tuple,
) -> str:
    """Return the text of DATASET.md."""
    generated = len(valid) + len(rejected)
    articles = {pair["article_id"] for pair in valid}
    lines = [
        "# Hebrew simplification pairs",
        "",
        "Complex Hebrew Wikipedia sentences paired with simple rewrites.",
        "",
        "## Funnel",
        "",
        f"- Source sentences: {generation.source_count:,}",
        f"- Generated pairs: {generated:,}",
        f"- Valid pairs: {len(valid):,} from {len(articles):,} articles "
        f"(pass rate {len(valid) / max(generated, 1):.1%})",
        f"- Rejected pairs: {len(rejected):,}",
        "",
        *shortfall_lines(len(valid), generated),
        "",
        "## Generation",
        "",
        f"- Model: {generation.model}",
        f"- User-message variant: {generation.variant}",
        f"- Prompt SHA-256: {generation.prompt_sha256}",
        "",
        "## Pairs per split and source length",
        "",
        *split_table(splits, buckets),
        "",
        "Splits are by article (a stable hash of the article id), so no",
        "article appears in two splits.",
        "",
        "## Thresholds",
        "",
    ]
    for name in THRESHOLD_NAMES:
        lines.append(f"- `{name}` = {getattr(config, name)}")
    lines += ["", "## Rejection reasons", "", "A pair can have several.", ""]
    for reason, count in rejection_histogram(rejected).most_common():
        lines.append(f"- {reason}: {count:,}")
    lines += [
        "",
        "## Audit",
        "",
        "Not filled in yet. After filling reports/audit_sample.csv, run",
        "`uv run scripts/05_filter_pairs.py --summarize-audit`.",
        "",
    ]
    return "\n".join(lines)
