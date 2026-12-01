"""Track 3 Step 1: parse Hebrew Wiktionary and select C1, unpack, and word sources.

Runs locally on CPU using the cached DictaBERT analyzer (data/analyzer_cache.jsonl),
Hebrew Wikipedia lemma ranks (data/lemma_counts.tsv), data/news_sources.jsonl, and
the Hebrew Wiktionary XML dump (data/hewiktionary-latest-pages-articles.xml.bz2).

Usage:
    uv run python scripts/circ_1_collect.py
    uv run python scripts/circ_1_collect.py --word-count 3000 --unpack-count 1500
    uv run python scripts/circ_1_collect.py --rehearsal
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from hebsimp.analyzer import analyze
from hebsimp.circ_pipeline import (
    load_wiktionary_index,
    parse_wiktionary_dump,
    pick_c1_sources,
    pick_unpack_sources,
    pick_word_targets,
    save_wiktionary_index,
)
from hebsimp.cli import make_parser, print_mode, write_report
from hebsimp.config import (
    CIRC_UNPACK_SOURCES_PATH,
    CIRC_WORD_SOURCES_PATH,
    DATA_DIR,
    NEWS_C1_SOURCES_PATH,
    NEWS_SOURCES_PATH,
    REHEARSAL,
    WIKTIONARY_INDEX_PATH,
    WIKTIONARY_XML_PATH,
)
from hebsimp.jsonl_io import read_jsonl, write_jsonl_atomic
from hebsimp.whitelist import load_lemma_ranks


def _existing_news_pair_ids(data_dir: Path) -> set[str]:
    seen: set[str] = set()
    for split in ("train", "dev", "test"):
        path = data_dir / f"news_pairs_{split}.jsonl"
        if path.exists():
            for row in read_jsonl(path):
                seen.add(str(row["id"]))
    return seen


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument("--news-sources", type=Path, default=NEWS_SOURCES_PATH)
    parser.add_argument("--wiktionary-xml", type=Path, default=WIKTIONARY_XML_PATH)
    parser.add_argument("--wiktionary-index", type=Path, default=WIKTIONARY_INDEX_PATH)
    parser.add_argument("--c1-out", type=Path, default=NEWS_C1_SOURCES_PATH)
    parser.add_argument("--unpack-out", type=Path, default=CIRC_UNPACK_SOURCES_PATH)
    parser.add_argument("--word-out", type=Path, default=CIRC_WORD_SOURCES_PATH)
    parser.add_argument("--c1-count", type=int, default=15 if REHEARSAL else 1_200)
    parser.add_argument("--unpack-count", type=int, default=15 if REHEARSAL else 1_500)
    parser.add_argument("--word-count", type=int, default=25 if REHEARSAL else 3_000)
    parser.add_argument(
        "--max-analyze",
        type=int,
        default=40 if REHEARSAL else 6_000,
        help="cap source rows analyzed when selecting C1/unpack/word items",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    print_mode()

    if args.wiktionary_index.exists() and not args.force:
        wiktionary = load_wiktionary_index(args.wiktionary_index)
        print(f"Loaded {len(wiktionary):,} entries from {args.wiktionary_index}")
    elif args.wiktionary_xml.exists():
        print(f"Parsing {args.wiktionary_xml}...")
        wiktionary = parse_wiktionary_dump(args.wiktionary_xml)
        save_wiktionary_index(wiktionary, args.wiktionary_index)
        print(f"Saved {len(wiktionary):,} entries to {args.wiktionary_index}")
    else:
        wiktionary = {}
        print(f"Warning: {args.wiktionary_xml} missing; skipping Wiktionary glosses.")

    sources = read_jsonl(args.news_sources)
    # Prioritize news articles first, keeping split order deterministic.
    ordered = sorted(
        sources,
        key=lambda r: (0 if r.get("domain", "news") == "news" else 1, r["id"]),
    )[: args.max_analyze]

    print(f"Analyzing {len(ordered):,} candidate sentences (using disk cache)...")
    analyzed_list = analyze([r["source"] for r in ordered])
    analyzed_by_text = {a.text: a for a in analyzed_list}
    lemma_ranks = load_lemma_ranks()

    existing_ids = _existing_news_pair_ids(DATA_DIR)
    c1_rows = pick_c1_sources(
        ordered,
        analyzed_by_text,
        lemma_ranks,
        max_count=args.c1_count,
        exclude_ids=existing_ids,
    )
    if len(c1_rows) < args.c1_count:
        c1_rows = pick_c1_sources(
            ordered, analyzed_by_text, lemma_ranks, max_count=args.c1_count
        )
    unpack_rows = pick_unpack_sources(
        ordered, analyzed_by_text, lemma_ranks, max_count=args.unpack_count
    )
    word_rows = pick_word_targets(
        ordered,
        analyzed_by_text,
        lemma_ranks,
        wiktionary,
        max_count=args.word_count,
    )

    write_jsonl_atomic(args.c1_out, c1_rows, args.force)
    write_jsonl_atomic(args.unpack_out, unpack_rows, args.force)
    write_jsonl_atomic(args.word_out, word_rows, args.force)

    wikt_hits = sum(1 for r in word_rows if r.get("wiktionary"))
    pos_counts = Counter(r["pos"] for r in word_rows)
    lines = [
        "# Track 3 C1 & Circumlocution Sources",
        "",
        f"- Wiktionary index entries: {len(wiktionary):,}",
        f"- Source sentences scanned: {len(ordered):,}",
        f"- C1 sources: {len(c1_rows):,} -> `{args.c1_out.name}`",
        f"- Unpack sources: {len(unpack_rows):,} -> `{args.unpack_out.name}`",
        f"- Word targets: {len(word_rows):,} ({wikt_hits:,} wikt) -> "
        f"`{args.word_out.name}`",
        f"- Word POS breakdown: {dict(sorted(pos_counts.items()))}",
    ]
    print("\n".join(lines))
    write_report("circ_sources.md", lines)


if __name__ == "__main__":
    main()
