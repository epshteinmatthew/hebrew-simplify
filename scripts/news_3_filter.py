"""Track 2 Step 3: filter teacher news pairs with strict anti-omission checks.

Validates data/news_raw_pairs.jsonl using the anti-omission profiles
(min_length_ratio, forbid_new_pronouns, min_noun_retention, max_kept_source_nouns=0)
and writes data/news_pairs_{train,dev,test}.jsonl + reports/news_filter.md.

Usage:
    uv run python scripts/news_3_filter.py [--force]
    uv run python scripts/news_3_filter.py --rehearsal --force
"""

from collections import Counter
from pathlib import Path

from hebsimp.cli import make_parser, print_mode, write_report
from hebsimp.config import ANALYSIS_CHUNK_SIZE, DATA_DIR, NEWS_RAW_PAIRS_PATH, REHEARSAL
from hebsimp.hebrew_text import normalize_for_dedup
from hebsimp.jsonl_io import read_jsonl, write_jsonl_atomic
from hebsimp.news_pipeline import news_training_filter_profile
from hebsimp.splits import split_pairs
from hebsimp.validator import ValidationProfile, profile_by_name, validate_many


def filter_news_pairs(
    raw: list[dict],
    profiles: dict[str, ValidationProfile],
    chunk_size: int = ANALYSIS_CHUNK_SIZE,
) -> tuple[list[dict], list[dict]]:
    non_empty = [r for r in raw if r.get("output", "").strip()]
    empty_rej = [
        {**r, "reasons": ["EMPTY_OUTPUT"]}
        for r in raw
        if not r.get("output", "").strip()
    ]

    valid: list[dict] = []
    rejected: list[dict] = list(empty_rej)
    by_level: dict[str, list[dict]] = {}
    for row in non_empty:
        by_level.setdefault(row.get("level", "intermediate"), []).append(row)

    for level, rows in by_level.items():
        profile = profiles.get(level, profiles["intermediate"])
        for start in range(0, len(rows), chunk_size):
            chunk = rows[start : start + chunk_size]
            pairs = [(r["source"], r["output"]) for r in chunk]
            for row, verdict in zip(
                chunk, validate_many(pairs, profile=profile), strict=True
            ):
                if verdict.passed:
                    valid.append({**row, "similarity": round(verdict.similarity, 4)})
                else:
                    reasons = [f.reason.value for f in verdict.failures]
                    rejected.append({**row, "reasons": reasons})

    seen: set[tuple[str, str]] = set()
    unique: list[dict] = []
    for row in sorted(valid, key=lambda r: (r["id"], r.get("level", ""))):
        key = (row.get("level", ""), normalize_for_dedup(row["output"]))
        if key in seen:
            rejected.append({**row, "reasons": ["DUPLICATE_OUTPUT"]})
            continue
        seen.add(key)
        unique.append(row)
    return unique, rejected


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument("--input", type=Path, default=NEWS_RAW_PAIRS_PATH)
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    print_mode()

    raw = read_jsonl(args.input)
    profiles = {
        "intermediate": news_training_filter_profile(),
        "beginner": profile_by_name("beginner"),
    }
    chunk_size = 20 if REHEARSAL else ANALYSIS_CHUNK_SIZE
    valid, rejected = filter_news_pairs(raw, profiles, chunk_size=chunk_size)
    splits = split_pairs(valid)

    for name, rows in splits.items():
        write_jsonl_atomic(args.out_dir / f"news_pairs_{name}.jsonl", rows, args.force)
    write_jsonl_atomic(args.out_dir / "news_pairs_rejected.jsonl", rejected, args.force)

    hist: Counter[str] = Counter()
    for row in rejected:
        hist.update(row["reasons"])

    lines = [
        "# News pair filter",
        "",
        f"- Raw pairs: {len(raw):,}",
        f"- Valid pairs: {len(valid):,} ({len(valid) / max(len(raw), 1):.1%})",
        f"- Rejected: {len(rejected):,}",
        "- Splits: " + ", ".join(f"{n} {len(p):,}" for n, p in splits.items()),
        "",
        "## Top rejection reasons",
        "",
        *[f"- {reason}: {count:,}" for reason, count in hist.most_common()],
    ]
    print("\n".join(lines))
    write_report("news_filter.md", lines)


if __name__ == "__main__":
    main()
