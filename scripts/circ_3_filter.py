"""Track 3 Step 3: filter C1, unpack, and word circumlocution pairs and merge dataset.

Validates:
- C1 pairs via training_filter_profiles()["c1"] + Factuality NLI
- Unpack pairs via circumlocution_profile(level=lv) + Factuality NLI
- Word pairs via check_word_circumlocution (echo/chatter/contextual LaBSE/rank)

Outputs data/multitask_{train,dev,test}.jsonl (optionally merging existing
data/news_pairs_{train,dev,test}.jsonl) and reports/circ_filter.md.

Usage:
    uv run python scripts/circ_3_filter.py --nli --force
    uv run python scripts/circ_3_filter.py --rehearsal --force
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from hebsimp.analyzer import analyze
from hebsimp.circ_pipeline import check_word_circumlocution, splice_word_replacement
from hebsimp.cli import make_parser, print_mode, write_report
from hebsimp.config import (
    ANALYSIS_CHUNK_SIZE,
    CIRC_UNPACK_RAW_PAIRS_PATH,
    CIRC_WORD_RAW_PAIRS_PATH,
    DATA_DIR,
    FACTUALITY_NLI_DIR,
    NEWS_C1_RAW_PAIRS_PATH,
    REHEARSAL,
)
from hebsimp.hebrew_text import normalize_for_dedup
from hebsimp.jsonl_io import read_jsonl, write_jsonl_atomic
from hebsimp.news_pipeline import training_filter_profiles
from hebsimp.nli import DEFAULT_NLI_MODEL, NLIFunction, get_nli_verifier
from hebsimp.validator import (
    circumlocution_profile,
    contains_unknown_verb,
    labse_similarities,
    validate_many,
)
from hebsimp.whitelist import load_lemma_ranks


def _filter_sentence_task(
    rows: list[dict],
    profiles_by_level: dict,
    *,
    task: str,
    chunk_size: int,
    check_verbs: bool,
    nli_function: NLIFunction | None,
    run_nli: str,
) -> tuple[list[dict], list[dict]]:
    valid: list[dict] = []
    rejected: list[dict] = []
    by_level: dict[str, list[dict]] = {}
    for row in rows:
        out = str(row.get("output") or "").strip()
        if not out:
            rejected.append({**row, "reasons": ["EMPTY_OUTPUT"]})
            continue
        by_level.setdefault(row["level"], []).append(row)

    for level, level_rows in by_level.items():
        profile = profiles_by_level[level]
        for start in range(0, len(level_rows), chunk_size):
            chunk = level_rows[start : start + chunk_size]
            pairs = [(r["source"], r["output"]) for r in chunk]
            prevs = [str(r.get("prev_context", "")) for r in chunk]
            verdicts = validate_many(
                pairs,
                profile=profile,
                prev_contexts=prevs,
                nli_function=nli_function,
                run_nli=run_nli,
            )
            passed: list[tuple[dict, float]] = []
            for r, v in zip(chunk, verdicts, strict=True):
                if v.passed:
                    passed.append((r, v.similarity))
                else:
                    rejected.append(
                        {**r, "reasons": [f.reason.value for f in v.failures]}
                    )
            if check_verbs and passed:
                analyzed = analyze(
                    [r["source"] for r, _ in passed] + [r["output"] for r, _ in passed]
                )
                half = len(passed)
                for idx, (r, sim) in enumerate(passed):
                    if contains_unknown_verb(analyzed[idx], analyzed[half + idx]):
                        rejected.append({**r, "reasons": ["CORRUPTED_VERB"]})
                    else:
                        valid.append({**r, "task": task, "similarity": round(sim, 4)})
            else:
                for r, sim in passed:
                    valid.append({**r, "task": task, "similarity": round(sim, 4)})
    return valid, rejected


def _filter_word_task(
    raw_rows: list[dict],
    lemma_ranks: dict[str, int],
    *,
    chunk_size: int,
) -> tuple[list[dict], list[dict]]:
    expanded: list[dict] = []
    rejected: list[dict] = []
    for row in raw_rows:
        parsed = row.get("parsed") or {}
        if not parsed:
            rejected.append({**row, "reasons": ["JSON_PARSE_ERROR"]})
            continue
        for level, entry in parsed.items():
            if not isinstance(entry, dict):
                continue
            rep = str(entry.get("replace") or "").strip()
            gloss = str(entry.get("gloss") or "").strip()
            if not rep or not gloss:
                continue
            spliced = splice_word_replacement(row["sentence"], row["target"], rep)
            expanded.append(
                {
                    "id": row["id"],
                    "article_id": row["article_id"],
                    "split": row["split"],
                    "domain": row.get("domain", "news"),
                    "task": "word",
                    "level": level,
                    "sentence": row["sentence"],
                    "target": row["target"],
                    "lemma": row["lemma"],
                    "rank": row["rank"],
                    "replace": rep,
                    "gloss": gloss,
                    "spliced": spliced,
                    "output": f"החלפה: {rep}\nהסבר: {gloss}",
                }
            )

    valid: list[dict] = []
    for start in range(0, len(expanded), chunk_size):
        chunk = expanded[start : start + chunk_size]
        gloss_analyzed = analyze([r["gloss"] for r in chunk])
        sims = labse_similarities(
            [r["sentence"] for r in chunk], [r["spliced"] for r in chunk]
        )
        for row, gl_a, sim in zip(chunk, gloss_analyzed, sims, strict=True):
            reasons = check_word_circumlocution(
                target=row["target"],
                target_rank=int(row["rank"]),
                level=row["level"],
                replace=row["replace"],
                gloss=row["gloss"],
                spliced_similarity=sim,
                gloss_analyzed=gl_a,
                lemma_ranks=lemma_ranks,
                target_lemma=str(row.get("lemma", "")),
            )
            if reasons:
                rejected.append({**row, "reasons": reasons})
            else:
                clean_row = {k: v for k, v in row.items() if k != "spliced"}
                valid.append({**clean_row, "similarity": round(sim, 4)})
    return valid, rejected


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--c1-in", type=Path, default=NEWS_C1_RAW_PAIRS_PATH)
    parser.add_argument("--unpack-in", type=Path, default=CIRC_UNPACK_RAW_PAIRS_PATH)
    parser.add_argument("--word-in", type=Path, default=CIRC_WORD_RAW_PAIRS_PATH)
    parser.add_argument("--nli", action="store_true", help="enable Tier 1 NLI filter")
    parser.add_argument(
        "--nli-model",
        default=str(FACTUALITY_NLI_DIR)
        if (FACTUALITY_NLI_DIR / "config.json").exists()
        else DEFAULT_NLI_MODEL,
    )
    parser.add_argument("--run-nli", choices=("on_alert", "always"), default="always")
    parser.add_argument(
        "--no-merge-news",
        action="store_true",
        help="do not merge existing data/news_pairs_{train,dev,test}.jsonl",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    print_mode()

    chunk_size = 20 if REHEARSAL else ANALYSIS_CHUNK_SIZE
    nli_fn = get_nli_verifier(args.nli_model).score_pairs if args.nli else None
    run_nli = args.run_nli if args.nli else "never"

    all_valid: list[dict] = []
    all_rejected: list[dict] = []

    if args.c1_in.exists():
        c1_raw = read_jsonl(args.c1_in)
        if REHEARSAL and not (args.data_dir / "whitelist.txt").exists():
            from dataclasses import replace

            c1_profile = replace(
                circumlocution_profile(whitelist=frozenset(), level="c1"),
                name="c1",
            )
        else:
            c1_profile = training_filter_profiles()["c1"]
        c1_valid, c1_rej = _filter_sentence_task(
            c1_raw,
            {"c1": c1_profile},
            task="simplify",
            chunk_size=chunk_size,
            check_verbs=not REHEARSAL,
            nli_function=nli_fn,
            run_nli=run_nli,
        )
        all_valid.extend(c1_valid)
        all_rejected.extend(c1_rej)

    if args.unpack_in.exists():
        unpack_raw = read_jsonl(args.unpack_in)
        unpack_expanded: list[dict] = []
        for row in unpack_raw:
            parsed = row.get("parsed") or {}
            if not parsed:
                all_rejected.append({**row, "reasons": ["JSON_PARSE_ERROR"]})
                continue
            for level, text in parsed.items():
                unpack_expanded.append(
                    {
                        "id": row["id"],
                        "article_id": row["article_id"],
                        "split": row["split"],
                        "domain": row.get("domain", "news"),
                        "level": level,
                        "source": row["source"],
                        "prev_context": row.get("prev_context", ""),
                        "output": str(text).strip(),
                    }
                )
        fallback_wl = (
            frozenset()
            if REHEARSAL and not (args.data_dir / "whitelist.txt").exists()
            else None
        )
        unpack_profiles = {
            lv: circumlocution_profile(
                whitelist=fallback_wl, level=lv, strict_syntax=True
            )
            for lv in ("a1", "a2", "b1", "b2", "c1")
        }
        u_valid, u_rej = _filter_sentence_task(
            unpack_expanded,
            unpack_profiles,
            task="unpack",
            chunk_size=chunk_size,
            check_verbs=not REHEARSAL,
            nli_function=nli_fn,
            run_nli=run_nli,
        )
        all_valid.extend(u_valid)
        all_rejected.extend(u_rej)

    if args.word_in.exists():
        w_valid, w_rej = _filter_word_task(
            read_jsonl(args.word_in),
            load_lemma_ranks(),
            chunk_size=chunk_size,
        )
        all_valid.extend(w_valid)
        all_rejected.extend(w_rej)

    # Deduplicate per (task, level, output).
    seen: set[tuple[str, str, str]] = set()
    unique: list[dict] = []
    for row in all_valid:
        key = (
            row.get("task", "simplify"),
            row.get("level", ""),
            normalize_for_dedup(row["output"]),
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(row)

    splits: dict[str, list[dict]] = {"train": [], "dev": [], "test": []}
    for row in unique:
        splits.setdefault(row.get("split", "train"), []).append(row)

    if not args.no_merge_news:
        for split_name in ("train", "dev", "test"):
            news_path = args.data_dir / f"news_pairs_{split_name}.jsonl"
            if news_path.exists():
                for row in read_jsonl(news_path):
                    splits[split_name].append(
                        {**row, "task": row.get("task", "simplify")}
                    )

    for split_name, rows in splits.items():
        write_jsonl_atomic(
            args.data_dir / f"multitask_{split_name}.jsonl", rows, args.force
        )
    write_jsonl_atomic(args.data_dir / "circ_rejected.jsonl", all_rejected, args.force)

    bucket_counts = Counter(
        (r.get("task", "simplify"), r.get("level", "")) for r in unique
    )
    rej_hist: Counter[str] = Counter()
    for r in all_rejected:
        rej_hist.update(r.get("reasons", []))

    lines = [
        "# Track 3 C1 & Circumlocution Filter Report",
        "",
        f"- New valid pairs kept: {len(unique):,}",
        f"- Rejected items: {len(all_rejected):,}",
        f"- Merged splits: train {len(splits['train']):,}, "
        f"dev {len(splits['dev']):,}, test {len(splits['test']):,}",
        "",
        "## New valid pairs by (task, level)",
        "",
        *[
            f"- {task}/{lv}: {cnt:,}"
            for (task, lv), cnt in sorted(bucket_counts.items())
        ],
        "",
        "## Top rejection reasons",
        "",
        *[f"- {reason}: {cnt:,}" for reason, cnt in rej_hist.most_common()],
    ]
    print("\n".join(lines))
    write_report("circ_filter.md", lines)


if __name__ == "__main__":
    main()
