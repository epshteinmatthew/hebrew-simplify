"""Step 2: collect the source sentences to simplify from Hebrew Wikipedia.

Reads articles in a seeded order (a different offset from Step 1), filters
and analyzes sentences, and keeps those that need simplifying until every
length bucket has SOURCES_PER_BUCKET. Progress is checkpointed in
data/sources_checkpoint.json, so a rerun resumes. Writes data/sources.jsonl,
data/gold_sources.csv and the review report (reports/sources_review.md and
reports/sources_review.csv).

--extend adds sources up to a larger --per-bucket, with new ids, without
touching existing ones (the D8 top-up).

Usage:
    uv run scripts/02_collect_sources.py [--per-bucket N] [--force]
    uv run scripts/02_collect_sources.py --extend --per-bucket N
"""

from collections import Counter

from hebsimp.cli import make_parser, print_mode, write_report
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
from hebsimp.device import set_seed
from hebsimp.jsonl_io import read_jsonl, write_jsonl_atomic
from hebsimp.records import SourceSentence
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
    checkpoint_for_extension,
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
    write_csv_atomic(SOURCES_REVIEW_PATH, REVIEW_HEADER, rows, force=True)
    print(f"Wrote {SOURCES_PATH} and {SOURCES_REVIEW_PATH}")


def write_gold_sources(records: list[SourceSentence], force: bool) -> None:
    """Write the gold-set sheet, unless it exists (Matthew may be filling it)."""
    if GOLD_SOURCES_PATH.exists() and not force:
        return
    rows = gold_rows(records, GOLD_SET_SIZE, RANDOM_SEED + GOLD_SEED_OFFSET)
    write_csv_atomic(GOLD_SOURCES_PATH, GOLD_HEADER, rows, force)
    print(f"Wrote {GOLD_SOURCES_PATH}: fill its simple column by hand.")


def report_lines(
    state: CollectionState, records: list[SourceSentence], per_bucket: int
) -> list[str]:
    """Return the Step 2 review report."""
    lines = [
        "# Source sentences review",
        "",
        "## Funnel",
        "",
        "| count | stage |",
        "|---|---|",
    ]
    for key, label in FUNNEL_STAGES:
        lines.append(f"| {state.funnel[key]:,} | {label} |")
    lines += [
        "",
        "## Per length bucket (words)",
        "",
        "| bucket | sources | shortfall |",
        "|---|---|---|",
    ]
    for (low, high), count in zip(LENGTH_BUCKETS, bucket_counts(records), strict=True):
        shortfall = f"{per_bucket - count:,}" if count < per_bucket else "-"
        lines.append(f"| {low}-{high} | {count:,} | {shortfall} |")
    lines += ["", "## Per split", ""]
    for split, count in sorted(Counter(record.split for record in records).items()):
        lines.append(f"- {split}: {count:,}")
    articles = {record.article_id for record in records}
    total_offlist = sum(len(record.offlist_lemmas) for record in records)
    lines += [
        "",
        f"- Distinct articles: {len(articles):,}",
        f"- Mean off-list lemmas per sentence: "
        f"{total_offlist / max(len(records), 1):.2f}",
        f"- Review sample, {SOURCES_REVIEW_PER_BUCKET} per bucket: "
        f"{SOURCES_REVIEW_PATH}",
    ]
    return lines


def collect(args) -> list[SourceSentence]:
    """Collect sources (from scratch, resuming, or extending) and write them."""
    if args.force:
        CHECKPOINT_PATH.unlink(missing_ok=True)
    if args.extend:
        existing = [SourceSentence(**data) for data in read_jsonl(SOURCES_PATH)]
        checkpoint_for_extension(existing, CHECKPOINT_PATH)
    articles = load_shuffled_articles(SOURCES_SEED_OFFSET)
    state = collect_sources(articles, args.per_bucket, checkpoint_path=CHECKPOINT_PATH)
    problems = find_problems(state.records)
    if problems:
        raise SystemExit(
            f"{len(problems)} records break the Step 2 rules, first: {problems[0]}. "
            "Fix the cause, then rerun with --force."
        )
    write_outputs(state, force=args.force or args.extend)
    write_gold_sources(state.records, args.force)
    return state.records


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument(
        "--per-bucket", type=int, default=SOURCES_PER_BUCKET, help="sources per bucket"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="start over: delete the checkpoint and overwrite the outputs",
    )
    parser.add_argument(
        "--extend",
        action="store_true",
        help="add sources up to --per-bucket with new ids; existing ones are kept",
    )
    args = parser.parse_args()
    print_mode()
    set_seed()

    if SOURCES_PATH.exists() and not (args.force or args.extend):
        print(f"{SOURCES_PATH} exists; reporting on it. Pass --force to rebuild.")
        records = [SourceSentence(**data) for data in read_jsonl(SOURCES_PATH)]
        write_gold_sources(records, force=False)
    else:
        records = collect(args)
    state = load_checkpoint(CHECKPOINT_PATH)
    write_report("sources_review.md", report_lines(state, records, args.per_bucket))


if __name__ == "__main__":
    main()
