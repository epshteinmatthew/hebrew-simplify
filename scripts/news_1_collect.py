"""Track 2 Step 1: collect Hebrew news + Wikipedia sources with prev_context.

Reads any local .txt articles in data/news_raw/ and streams open Hugging Face
Hebrew news datasets (default biunlp/HeSum, fallback imvladikon/hebrew_news),
splits them into clean sentences, mixes in Wikipedia sources from
data/sources.jsonl, and writes data/news_sources.jsonl.

Usage:
    uv run python scripts/news_1_collect.py [--news-count 9000] [--wiki-count 6000]
    uv run python scripts/news_1_collect.py --local-only
    uv run python scripts/news_1_collect.py --rehearsal
"""

from collections import Counter
from pathlib import Path

from hebsimp.cli import make_parser, print_mode, write_report
from hebsimp.config import (
    NEWS_DATASETS,
    NEWS_RAW_DIR,
    NEWS_SOURCES_PATH,
    REHEARSAL,
)
from hebsimp.jsonl_io import write_jsonl_atomic
from hebsimp.news_pipeline import (
    NewsArticle,
    collect_news_sources,
    iter_hf_news_articles,
    load_local_news_articles,
    rehearsal_news_articles,
)
from hebsimp.sources import SOURCES_PATH


def load_articles(args) -> list[NewsArticle]:
    if REHEARSAL:
        return rehearsal_news_articles()
    articles = load_local_news_articles(args.raw_dir)
    if args.local_only:
        return articles
    datasets_to_try = [args.dataset] if args.dataset else list(NEWS_DATASETS)
    for name in datasets_to_try:
        try:
            hf_articles = iter_hf_news_articles(name, limit=args.max_hf_articles)
            print(f"Loaded {len(hf_articles):,} articles from {name}")
            articles.extend(hf_articles)
            if len(articles) >= args.max_hf_articles:
                break
        except Exception as error:
            print(f"Warning: could not load {name} ({type(error).__name__}: {error})")
    return articles


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument("--raw-dir", type=Path, default=NEWS_RAW_DIR)
    parser.add_argument("--output", type=Path, default=NEWS_SOURCES_PATH)
    parser.add_argument("--dataset", help="specific Hugging Face dataset id")
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--max-hf-articles", type=int, default=4_000)
    parser.add_argument("--news-count", type=int, default=40 if REHEARSAL else 9_000)
    parser.add_argument("--wiki-count", type=int, default=20 if REHEARSAL else 6_000)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    print_mode()

    articles = load_articles(args)
    if not articles:
        raise SystemExit(
            f"No news articles found. Add .txt files to {args.raw_dir} "
            "or check network."
        )
    records, counts = collect_news_sources(
        articles,
        SOURCES_PATH,
        news_limit=args.news_count,
        wiki_limit=args.wiki_count,
    )
    write_jsonl_atomic(args.output, records, force=args.force)

    split_counts = Counter(r["split"] for r in records)
    domain_counts = Counter(r["domain"] for r in records)
    lines = [
        "# News sources",
        "",
        f"- Total kept: {len(records):,}",
        f"- Domains: {dict(domain_counts)}",
        f"- Splits: {dict(split_counts)}",
        f"- Funnel: {dict(counts)}",
    ]
    print("\n".join(lines))
    write_report("news_sources.md", lines)


if __name__ == "__main__":
    main()
