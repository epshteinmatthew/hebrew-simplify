"""Step 5: filter the generated pairs and write the dataset.

Cleans each output, rejects bad pairs (stop reason and empty output first,
then the validator, then duplicates), and writes the passing pairs by their
source's split to data/pairs_{train,dev,test}.jsonl, the rest with every
failure reason to data/pairs_rejected.jsonl, a 300-pair audit sample to
fill in by hand (reports/audit_sample.csv), and data/DATASET.md.
Validation is cached in data/validation_cache.jsonl, so a rerun resumes.

Usage:
    uv run scripts/05_filter_pairs.py [--force]
    uv run scripts/05_filter_pairs.py --summarize-audit
"""

import csv

from hebsimp.batch_runner import RAW_PAIRS_PATH, read_frozen_prompt
from hebsimp.cli import make_parser, print_mode, write_report
from hebsimp.config import (
    ANALYSIS_CHUNK_SIZE,
    AUDIT_SAMPLE_SIZE,
    AUDIT_SEED_OFFSET,
    CONFIDENCE_Z,
    DATA_DIR,
    LENGTH_BUCKETS,
    MAX_AUDIT_ERROR_RATE,
    RANDOM_SEED,
    REPORTS_DIR,
)
from hebsimp.csv_io import CSV_ENCODING, write_csv_atomic
from hebsimp.dataset_card import GenerationInfo, dataset_card
from hebsimp.jsonl_io import read_jsonl, write_jsonl_atomic, write_lines_atomic
from hebsimp.pair_filter import (
    AUDIT_HEADER,
    audit_error_counts,
    audit_rows,
    filter_pairs,
    make_cached_validator,
    pairs_path,
    rejection_histogram,
    wilson_interval,
)
from hebsimp.records import SourceSentence
from hebsimp.sources import SOURCES_PATH
from hebsimp.splits import split_pairs

REJECTED_PATH = DATA_DIR / "pairs_rejected.jsonl"
AUDIT_PATH = REPORTS_DIR / "audit_sample.csv"
CARD_PATH = DATA_DIR / "DATASET.md"
VALIDATION_CACHE_PATH = DATA_DIR / "validation_cache.jsonl"


def read_audit() -> list[dict]:
    with AUDIT_PATH.open(encoding=CSV_ENCODING, newline="") as file:
        return list(csv.DictReader(file))


def audit_lines() -> list[str]:
    """Return one line per audit column: error rate with its 95% interval."""
    lines = []
    for column, (errors, answered) in audit_error_counts(read_audit()).items():
        if answered == 0:
            lines.append(f"{column}: not filled in yet")
            continue
        low, high = wilson_interval(errors, answered, CONFIDENCE_Z)
        verdict = "OK" if high <= MAX_AUDIT_ERROR_RATE else "CHECK"
        lines.append(
            f"{column}: {errors}/{answered} errors = {errors / answered:.1%} "
            f"(95% CI {low:.1%}-{high:.1%}) {verdict}"
        )
    return lines


def write_outputs(valid, rejected, splits, force: bool) -> None:
    write_jsonl_atomic(REJECTED_PATH, rejected, force)
    for name, pairs in splits.items():
        write_jsonl_atomic(pairs_path(name), pairs, force)
    rows = audit_rows(valid, AUDIT_SAMPLE_SIZE, RANDOM_SEED + AUDIT_SEED_OFFSET)
    write_csv_atomic(AUDIT_PATH, AUDIT_HEADER, rows, force)


def report_lines(raw_count: int, valid, rejected, splits) -> list[str]:
    lines = [
        "# Pair filter",
        "",
        "| count | stage |",
        "|---|---|",
        f"| {raw_count:,} | raw pairs |",
        f"| {len(valid):,} | valid ({len(valid) / max(raw_count, 1):.1%}) |",
        f"| {len(rejected):,} | rejected |",
        "",
        "Rejection reasons (a pair can have several):",
        "",
    ]
    for reason, count in rejection_histogram(rejected).most_common():
        lines.append(f"- {reason}: {count:,}")
    lines += [
        "",
        "Splits: " + ", ".join(f"{n} {len(p):,}" for n, p in splits.items()),
        f"Dataset card: {CARD_PATH}",
        f"Audit sample to fill in by hand: {AUDIT_PATH}",
    ]
    return lines


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument("--force", action="store_true", help="overwrite outputs")
    parser.add_argument("--summarize-audit", action="store_true")
    args = parser.parse_args()
    print_mode()
    if args.summarize_audit:
        print("\n".join(audit_lines()))
        return

    sources = {}
    for data in read_jsonl(SOURCES_PATH):
        sources[data["id"]] = SourceSentence(**data)
    raw = read_jsonl(RAW_PAIRS_PATH)
    validator = make_cached_validator(VALIDATION_CACHE_PATH, ANALYSIS_CHUNK_SIZE)
    valid, rejected = filter_pairs(raw, sources, validator)
    splits = split_pairs(valid)
    write_outputs(valid, rejected, splits, args.force)

    frozen = read_frozen_prompt()
    generation = GenerationInfo(
        frozen.model, frozen.variant, frozen.sha256, source_count=len(sources)
    )
    card = dataset_card(valid, rejected, splits, generation, LENGTH_BUCKETS)
    write_lines_atomic(CARD_PATH, [card], args.force)
    lines = report_lines(len(raw), valid, rejected, splits)
    print("\n".join(lines))
    write_report("filter.md", lines)


if __name__ == "__main__":
    main()
