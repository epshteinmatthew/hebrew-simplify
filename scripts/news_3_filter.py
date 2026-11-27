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

from hebsimp.analyzer import analyze
from hebsimp.cli import make_parser, print_mode, write_report
from hebsimp.config import ANALYSIS_CHUNK_SIZE, DATA_DIR, NEWS_RAW_PAIRS_PATH, REHEARSAL
from hebsimp.hebrew_text import normalize_for_dedup
from hebsimp.jsonl_io import read_jsonl, write_jsonl_atomic
from hebsimp.news_pipeline import training_filter_profiles
from hebsimp.nli import DEFAULT_NLI_MODEL, NLIFunction, get_nli_verifier
from hebsimp.splits import split_pairs
from hebsimp.validator import (
    ValidationProfile,
    contains_unknown_verb,
    validate_many,
)


def filter_news_pairs(
    raw: list[dict],
    profiles: dict[str, ValidationProfile],
    chunk_size: int = ANALYSIS_CHUNK_SIZE,
    check_unknown_verbs: bool = True,
    nli_function: NLIFunction | None = None,
    run_nli: str = "on_alert",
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

    fallback_profile = profiles.get("b1") or next(iter(profiles.values()))
    for level, rows in by_level.items():
        profile = profiles.get(level, fallback_profile)
        for start in range(0, len(rows), chunk_size):
            chunk = rows[start : start + chunk_size]
            pairs = [(r["source"], r["output"]) for r in chunk]
            prev_contexts = [str(r.get("prev_context", "")) for r in chunk]
            verdicts = validate_many(
                pairs,
                profile=profile,
                prev_contexts=prev_contexts,
                nli_function=nli_function,
                run_nli=run_nli,
            )
            passed_rows: list[tuple[dict, float]] = []
            for row, verdict in zip(chunk, verdicts, strict=True):
                if verdict.passed:
                    passed_rows.append((row, verdict.similarity))
                else:
                    reasons = [f.reason.value for f in verdict.failures]
                    rejected.append({**row, "reasons": reasons})
            if check_unknown_verbs and passed_rows:
                srcs = [r["source"] for r, _sim in passed_rows]
                outs = [r["output"] for r, _sim in passed_rows]
                analyzed = analyze(srcs + outs)
                half = len(passed_rows)
                for pos, (row, sim) in enumerate(passed_rows):
                    if contains_unknown_verb(analyzed[pos], analyzed[half + pos]):
                        rejected.append({**row, "reasons": ["CORRUPTED_VERB"]})
                    else:
                        valid.append({**row, "similarity": round(sim, 4)})
            else:
                for row, sim in passed_rows:
                    valid.append({**row, "similarity": round(sim, 4)})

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
    parser.add_argument(
        "--nli", action="store_true", help="enable Tier 1 NLI filtering"
    )
    parser.add_argument("--nli-model", default=DEFAULT_NLI_MODEL)
    parser.add_argument(
        "--run-nli",
        choices=("on_alert", "always"),
        default="always",
        help="run NLI on alerts only or on all candidate pairs when --nli is passed",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    print_mode()

    raw = read_jsonl(args.input)
    profiles = training_filter_profiles()
    chunk_size = 20 if REHEARSAL else ANALYSIS_CHUNK_SIZE
    nli_fn = get_nli_verifier(args.nli_model).score_pairs if args.nli else None
    valid, rejected = filter_news_pairs(
        raw,
        profiles,
        chunk_size=chunk_size,
        check_unknown_verbs=not REHEARSAL,
        nli_function=nli_fn,
        run_nli=args.run_nli if args.nli else "never",
    )
    splits = split_pairs(valid)

    for name, rows in splits.items():
        write_jsonl_atomic(args.out_dir / f"news_pairs_{name}.jsonl", rows, args.force)
    write_jsonl_atomic(args.out_dir / "news_pairs_rejected.jsonl", rejected, args.force)

    hist: Counter[str] = Counter()
    for row in rejected:
        hist.update(row["reasons"])
    level_counts = Counter(row.get("level", "intermediate") for row in valid)

    lines = [
        "# News pair filter",
        "",
        f"- Raw pairs: {len(raw):,}",
        f"- Valid pairs: {len(valid):,} ({len(valid) / max(len(raw), 1):.1%})",
        f"- Valid by level: {dict(sorted(level_counts.items()))}",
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
