"""Step 2: collect the source sentences to simplify from Hebrew Wikipedia.

Reads articles in a seeded order (a different offset from Step 1), filters
and analyzes sentences, and keeps those that need simplifying until every
length bucket has SOURCES_PER_BUCKET. Progress is checkpointed in
data/sources_checkpoint.json, so a rerun resumes. Writes data/sources.jsonl
and data/sources_review.csv, then prints the Step 2 report.

Usage:
    uv run scripts/02_collect_sources.py [--per-bucket N] [--force]
"""

import argparse

from hebsimp.config import (
    GOLD_SEED_OFFSET,
    GOLD_SET_SIZE,
    LENGTH_BUCKETS,
    RANDOM_SEED,
    SOURCES_PER_BUCKET,
    SOURCES_REVIEW_PER_BUCKET,
    SOURCES_SEED_OFFSET,
)
from hebsimp.csv_io import write_csv_atomic
from hebsimp.jsonl_io import read_jsonl, write_jsonl_atomic
from hebsimp.records import SourceSentence
from hebsimp.runtime import set_seed
from hebsimp.sources import (
    CHECKPOINT_PATH,
    FUNNEL_STAGES,
    GOLD_HEADER,
    GOLD_SOURCES_PATH,
    REVIEW_HEADER,
    SOURCES_PATH,
    SOURCES_REVIEW_PATH,
    CollectionState,
    bucket_counts,
    collect_sources,
    find_problems,
    gold_rows,
    load_checkpoint,
    review_row,
    review_sample,
)
from hebsimp.wikipedia import load_shuffled_articles


def write_outputs(state: CollectionState, force: bool) -> None:
    """Write sources.jsonl and the review CSV."""
    write_jsonl_atomic(SOURCES_PATH, state.records, force)
    sample = review_sample(state.records, SOURCES_REVIEW_PER_BUCKET, RANDOM_SEED)
    rows = [review_row(record) for record in sample]
    write_csv_atomic(SOURCES_REVIEW_PATH, REVIEW_HEADER, rows, force)
    print(f"Wrote {SOURCES_PATH} and {SOURCES_REVIEW_PATH}")


def write_gold_sources(records: list[SourceSentence], force: bool) -> None:
    """Write the gold-set sheet, unless it exists (Matthew may be filling it)."""
    if GOLD_SOURCES_PATH.exists() and not force:
        return
    rows = gold_rows(records, GOLD_SET_SIZE, RANDOM_SEED + GOLD_SEED_OFFSET)
    write_csv_atomic(GOLD_SOURCES_PATH, GOLD_HEADER, rows, force)
    print(f"Wrote {GOLD_SOURCES_PATH}: fill its simple column by hand.")


def print_report(state: CollectionState, per_bucket: int) -> None:
    """Print the Step 2 report numbers."""
    print("\nFunnel:")
    for key, label in FUNNEL_STAGES:
        print(f"  {state.funnel[key]:>10,}  {label}")

    print("\nPer length bucket (words):")
    for (low, high), count in zip(
        LENGTH_BUCKETS, bucket_counts(state.records), strict=True
    ):
        shortfall = f"  SHORT by {per_bucket - count:,}" if count < per_bucket else ""
        print(f"  {low:>2}-{high:<2}  {count:>7,}{shortfall}")

    articles = {record.article_id for record in state.records}
    print(f"\nDistinct articles: {len(articles):,}")
    total_offlist = sum(len(record.offlist_lemmas) for record in state.records)
    print(
        f"Mean off-list lemmas per sentence: {total_offlist / len(state.records):.2f}"
    )
    print(f"Review sample: {SOURCES_REVIEW_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--per-bucket", type=int, default=SOURCES_PER_BUCKET, help="sources per bucket"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="start over: delete the checkpoint and overwrite the outputs",
    )
    args = parser.parse_args()
    set_seed()

    if SOURCES_PATH.exists() and not args.force:
        print(f"{SOURCES_PATH} exists; reporting on it. Pass --force to rebuild.")
        print_report(load_checkpoint(CHECKPOINT_PATH), args.per_bucket)
        records = [SourceSentence(**data) for data in read_jsonl(SOURCES_PATH)]
        write_gold_sources(records, force=False)
        return
    if args.force:
        CHECKPOINT_PATH.unlink(missing_ok=True)

    articles = load_shuffled_articles(SOURCES_SEED_OFFSET)
    state = collect_sources(articles, args.per_bucket, checkpoint_path=CHECKPOINT_PATH)
    problems = find_problems(state.records)
    if problems:
        raise SystemExit(
            f"{len(problems)} records break the Step 2 rules, first: {problems[0]}. "
            "Fix the cause, then rerun with --force."
        )
    write_outputs(state, args.force)
    write_gold_sources(state.records, args.force)
    print_report(state, args.per_bucket)


if __name__ == "__main__":
    main()
