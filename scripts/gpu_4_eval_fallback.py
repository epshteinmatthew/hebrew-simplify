"""GPU step 4: measure the fallback on its own.

Runs the fallback (hard-word substitution) on seeded dev sources and writes
reports/fallback_eval.md (share of hard words replaced, share of sentences
passing the validator, why candidates were rejected, seconds per sentence)
and reports/fallback_review.csv (random before/after pairs to read).
Runs on CPU too, just slower (about 10 seconds per sentence).

Usage:
    uv run python scripts/gpu_4_eval_fallback.py
    uv run python scripts/gpu_4_eval_fallback.py --sample-size 20 \\
        --report-name fallback_cpu_sample.md --csv-name fallback_cpu_sample.csv
"""

import random
import time

from hebsimp.analyzer import analyze
from hebsimp.cli import make_parser, print_mode, write_report
from hebsimp.config import (
    EVAL_SEED_OFFSET,
    FALLBACK_EVAL_SIZE,
    FALLBACK_REVIEW_SIZE,
    RANDOM_SEED,
    REPORTS_DIR,
)
from hebsimp.csv_io import write_csv_atomic
from hebsimp.device import set_seed
from hebsimp.evaluation import (
    fallback_report_lines,
    fallback_review_row,
    load_sources,
    sample_split,
)
from hebsimp.substitutor import real_fallback_tools, substitute_hard_words
from hebsimp.validator import validate_many

REVIEW_HEADER = ["id", "before", "after", "changes", "passes_validator", "reasons"]


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument("--sample-size", type=int, default=FALLBACK_EVAL_SIZE)
    parser.add_argument("--report-name", default="fallback_eval.md")
    parser.add_argument("--csv-name", default="fallback_review.csv")
    args = parser.parse_args()
    print_mode()
    set_seed()

    sample = sample_split(
        load_sources(), "dev", args.sample_size, RANDOM_SEED + EVAL_SEED_OFFSET
    )
    print(f"Running the fallback on {len(sample)} dev sources.")
    tools = real_fallback_tools()
    analyzed = analyze([record.text for record in sample])
    started = time.monotonic()
    results = []
    for sentence in analyzed:
        results.append(substitute_hard_words(sentence, tools))
    seconds = (time.monotonic() - started) / max(len(sample), 1)
    pairs = []
    for record, result in zip(sample, results, strict=True):
        pairs.append((record.text, result.text))
    verdicts = validate_many(pairs)
    write_report(args.report_name, fallback_report_lines(results, verdicts, seconds))

    rows = []
    for record, result, verdict in zip(sample, results, verdicts, strict=True):
        rows.append(fallback_review_row(record, result, verdict))
    size = min(FALLBACK_REVIEW_SIZE, len(rows))
    review = random.Random(RANDOM_SEED).sample(rows, size)
    write_csv_atomic(REPORTS_DIR / args.csv_name, REVIEW_HEADER, review, force=True)
    print(f"Review sheet: {REPORTS_DIR / args.csv_name}")


if __name__ == "__main__":
    main()
