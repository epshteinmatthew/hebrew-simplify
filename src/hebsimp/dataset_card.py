"""Write data/DATASET.md from the data itself, so no number in it is typed.

Example:
    dataset_card(valid, rejected, splits, "claude-...", "ab12...", LENGTH_BUCKETS)
    ->  "# Hebrew simplification pairs\\n\\n..."
"""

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
    "GENERATION_VARIANT",
    "MAX_AUDIT_ERROR_RATE",
)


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


def dataset_card(
    valid: list[dict],
    rejected: list[dict],
    splits: dict[str, list[dict]],
    model: str,
    prompt_sha256: str,
    buckets: tuple,
) -> str:
    """Return the text of DATASET.md."""
    articles = {pair["article_id"] for pair in valid}
    lines = [
        "# Hebrew simplification pairs",
        "",
        "Complex Hebrew Wikipedia sentences paired with simple rewrites.",
        "",
        f"- Valid pairs: {len(valid):,} from {len(articles):,} articles",
        f"- Rejected pairs: {len(rejected):,}",
        f"- Generation model: {model}",
        f"- Prompt SHA-256: {prompt_sha256}",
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
        "Not filled in yet. After filling data/audit_sample.csv, run",
        "`uv run scripts/05_filter_and_split.py --summarize-audit`.",
        "",
    ]
    return "\n".join(lines)
