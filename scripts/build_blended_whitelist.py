"""Rebuild data/lemma_counts.tsv + data/whitelist.txt using spoken+news+wiki blend.

Replaces Wikipedia-only lemma frequency (which over-ranked trivia like ראפר,
קתדרלה, פלך into A1/A2 while pushing everyday words like שלח, בקשה, תחושה
out) with a domain-balanced Zipf-log blend over:
- OpenSubtitles spoken Hebrew (data/he_subtitles_50k.txt, CC BY-SA 4.0)
- Hebrew news sentences (data/analyzer_cache.jsonl + data/news_sources.jsonl)
- Hebrew Wikipedia sample (data/whitelist_analysis.jsonl)

Usage:
    uv run python scripts/build_blended_whitelist.py --force
"""

from __future__ import annotations

from pathlib import Path

from hebsimp.cli import make_parser, write_report
from hebsimp.config import (
    ANALYZER_CACHE_PATH,
    DATA_DIR,
    NEWS_SOURCES_PATH,
    SUBTITLES_FREQ_PATH,
    WHITELIST_SIZE,
)
from hebsimp.jsonl_io import read_jsonl
from hebsimp.records import AnalyzedSentence, analyzed_sentence_from_dict
from hebsimp.whitelist import (
    ANALYSIS_CACHE_PATH,
    LEMMA_COUNTS_PATH,
    WHITELIST_PATH,
    build_blended_lemma_scores,
    load_lemma_ranks,
    ranked_lemmas,
    write_lemma_counts,
    write_whitelist,
)


def _read_subtitle_counts(path: Path) -> list[tuple[str, int]]:
    rows: list[tuple[str, int]] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].isdigit():
            rows.append((parts[0], int(parts[1])))
    return rows


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument("--wiki-analysis", type=Path, default=ANALYSIS_CACHE_PATH)
    parser.add_argument("--analyzer-cache", type=Path, default=ANALYZER_CACHE_PATH)
    parser.add_argument("--news-sources", type=Path, default=NEWS_SOURCES_PATH)
    parser.add_argument("--subtitles", type=Path, default=SUBTITLES_FREQ_PATH)
    parser.add_argument("--counts-out", type=Path, default=LEMMA_COUNTS_PATH)
    parser.add_argument("--whitelist-out", type=Path, default=WHITELIST_PATH)
    parser.add_argument("--whitelist-size", type=int, default=WHITELIST_SIZE)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    old_ranks = load_lemma_ranks(args.counts_out) if args.counts_out.exists() else {}
    if (
        args.counts_out.exists()
        and not (DATA_DIR / "lemma_counts.wiki.bak.tsv").exists()
    ):
        (DATA_DIR / "lemma_counts.wiki.bak.tsv").write_text(
            args.counts_out.read_text(encoding="utf-8"), encoding="utf-8"
        )

    news_texts = (
        {
            r["source"]
            for r in read_jsonl(args.news_sources)
            if r.get("domain") == "news"
        }
        if args.news_sources.exists()
        else set()
    )
    wiki_sents = [
        analyzed_sentence_from_dict(r) for r in read_jsonl(args.wiki_analysis)
    ]
    news_sents: list[AnalyzedSentence] = []
    extra_sents: list[AnalyzedSentence] = []
    if args.analyzer_cache.exists():
        for row in read_jsonl(args.analyzer_cache):
            sent = analyzed_sentence_from_dict(row["sentence"])
            if sent.text in news_texts:
                news_sents.append(sent)
            else:
                extra_sents.append(sent)

    sub_counts = _read_subtitle_counts(args.subtitles)
    blended = build_blended_lemma_scores(
        wiki_sents, news_sents, extra_sents, sub_counts
    )
    write_lemma_counts(blended, args.counts_out, args.force)
    write_whitelist(blended, args.whitelist_size, args.whitelist_out, args.force)

    ordered = [lem for lem, _ in ranked_lemmas(blended)]
    new_ranks = {lem: i + 1 for i, lem in enumerate(ordered)}
    probes = (
        "שלח",
        "בקשה",
        "רע",
        "תחושה",
        "אוכל",
        "דירה",
        "הבין",
        "כסף",
        "משטרה",
        "ממשלה",
        "ראפר",
        "קתדרלה",
        "פלך",
        "אציל",
        "אלבום",
    )
    lines = [
        "# Blended Learner Vocabulary Report",
        "",
        f"- Clean content lemmas: {len(ordered):,} (was {len(old_ranks):,})",
        f"- Inputs: wiki={len(wiki_sents):,} sents, news={len(news_sents):,} sents, "
        f"subtitles={len(sub_counts):,} surface entries",
        f"- Top 1,000 cutoff (`A1`): `{ordered[990:1005]}`",
        f"- Top 2,000 cutoff (`A2`): `{ordered[1990:2005]}`",
        "",
        "## Probe Shifts (`Wikipedia -> Blended`)",
        "",
        "| Lemma | Old Wiki Rank | New Blended Rank |",
        "|---|---:|---:|",
        *[
            f"| {p} | {old_ranks.get(p, '-')} | {new_ranks.get(p, '-')} |"
            for p in probes
        ],
    ]
    print("\n".join(lines))
    write_report("whitelist_blend.md", lines)


if __name__ == "__main__":
    main()
