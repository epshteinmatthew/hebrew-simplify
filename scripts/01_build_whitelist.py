"""Step 1: build the lemma whitelist from a sample of Hebrew Wikipedia.

Samples clean sentences in a seeded order, analyzes them (cached in
data/whitelist_analysis.jsonl, resumable), counts content-word lemmas, and
writes data/lemma_counts.tsv and data/whitelist.txt. Then writes the review
report, reports/whitelist_review.md.

Usage:
    uv run scripts/01_build_whitelist.py [--sample-size N] [--force]
"""

from hebsimp.cli import make_parser, print_mode, write_report
from hebsimp.config import (
    RANDOM_SEED,
    WHITELIST_SAMPLE_SENTENCES_CPU,
    WHITELIST_SAMPLE_SENTENCES_GPU,
    WHITELIST_SEED_OFFSET,
    WHITELIST_SIZE,
)
from hebsimp.device import detect_device, set_seed
from hebsimp.records import AnalyzedSentence
from hebsimp.validator import needs_simplifying, offlist_lemmas
from hebsimp.whitelist import (
    ANALYSIS_CACHE_PATH,
    LEMMA_COUNTS_PATH,
    WHITELIST_PATH,
    analyze_with_cache,
    count_content_lemmas,
    load_whitelist,
    measure_coverage,
    pick_random,
    ranked_lemmas,
    sample_sentence_texts,
    write_lemma_counts,
    write_whitelist,
)
from hebsimp.wikipedia import iter_clean_sentences, load_shuffled_articles

# Sentences shown with their off-list lemmas in the report (count).
REPORT_EXAMPLE_COUNT = 20
# Ranks printed around the whitelist cutoff (inclusive, 1-based).
REPORT_TOP_RANKS = (1, 50)
REPORT_CUTOFF_RANKS = (WHITELIST_SIZE - 50, WHITELIST_SIZE + 50)


def default_sample_size(device: str) -> int:
    """Return the plan's sample size for this device."""
    if device == "cpu":
        return WHITELIST_SAMPLE_SENTENCES_CPU
    return WHITELIST_SAMPLE_SENTENCES_GPU


def rank_lines(ranked: list[tuple[str, int]], first: int, last: int) -> list[str]:
    """Return a table of rank, count and lemma for ranks first..last."""
    lines = [f"Ranks {first}-{last}:", "", "| rank | count | lemma |", "|---|---|---|"]
    for rank in range(first, min(last, len(ranked)) + 1):
        lemma, count = ranked[rank - 1]
        lines.append(f"| {rank} | {count:,} | {lemma} |")
    return lines + [""]


def report_lines(analyzed: list[AnalyzedSentence]) -> list[str]:
    """Return the Step 1 review report."""
    whitelist = load_whitelist(WHITELIST_PATH)
    ranked = ranked_lemmas(count_content_lemmas(analyzed))
    stats = measure_coverage(analyzed, whitelist)
    needing = 0
    for sentence in analyzed:
        if needs_simplifying(sentence, whitelist):
            needing += 1
    lines = [
        "# Whitelist review",
        "",
        f"- Sentences analyzed: {len(analyzed):,}",
        f"- Distinct content lemmas: {len(ranked):,}",
        f"- Whitelist size: {WHITELIST_SIZE:,}",
        f"- Content-word tokens (not names): {stats.content_tokens:,}",
        f"- With no lemma from the analyzer: {stats.blank_share:.1%}",
        f"- Covered by the whitelist (of tokens with a lemma): "
        f"{stats.covered_share:.1%}",
        f"- Sentences that need simplifying: {needing / len(analyzed):.1%}",
        "",
        *rank_lines(ranked, *REPORT_TOP_RANKS),
        *rank_lines(ranked, *REPORT_CUTOFF_RANKS),
        f"{REPORT_EXAMPLE_COUNT} random sentences and their off-list lemmas:",
        "",
    ]
    for sentence in pick_random(analyzed, REPORT_EXAMPLE_COUNT, RANDOM_SEED):
        offlist = ", ".join(offlist_lemmas(sentence, whitelist)) or "-"
        lines += [f"- {sentence.text}", f"  - off-list: {offlist}"]
    return lines


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument("--sample-size", type=int, help="sentences to analyze")
    parser.add_argument(
        "--force",
        action="store_true",
        help="rebuild: delete the analysis cache and overwrite the outputs",
    )
    args = parser.parse_args()
    print_mode()
    set_seed()
    device = detect_device()
    sample_size = args.sample_size or default_sample_size(device)
    print(f"Device: {device}. Sample: {sample_size:,} sentences.")

    if args.force:
        ANALYSIS_CACHE_PATH.unlink(missing_ok=True)
    elif WHITELIST_PATH.exists():
        print(f"{WHITELIST_PATH} exists; reporting on it. Pass --force to rebuild.")

    articles = load_shuffled_articles(WHITELIST_SEED_OFFSET)
    texts = sample_sentence_texts(iter_clean_sentences(articles), sample_size)
    analyzed = analyze_with_cache(texts, ANALYSIS_CACHE_PATH)

    if args.force or not WHITELIST_PATH.exists():
        counts = count_content_lemmas(analyzed)
        write_lemma_counts(counts, LEMMA_COUNTS_PATH, force=args.force)
        write_whitelist(counts, WHITELIST_SIZE, WHITELIST_PATH, force=args.force)
        print(f"Wrote {LEMMA_COUNTS_PATH} and {WHITELIST_PATH}")

    write_report("whitelist_review.md", report_lines(analyzed))


if __name__ == "__main__":
    main()
