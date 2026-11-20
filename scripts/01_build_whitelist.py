"""Step 1: build the lemma whitelist from a sample of Hebrew Wikipedia.

Samples clean sentences in a seeded order, analyzes them (cached in
data/whitelist_analysis.jsonl, resumable), counts content-word lemmas, and
writes data/lemma_counts.tsv and data/whitelist.txt. Then prints the numbers
the Step 1 report asks for.

Usage:
    uv run scripts/01_build_whitelist.py [--sample-size N] [--force]
"""

import argparse

from hebsimp.config import (
    RANDOM_SEED,
    WHITELIST_SAMPLE_SENTENCES_CPU,
    WHITELIST_SAMPLE_SENTENCES_GPU,
    WHITELIST_SEED_OFFSET,
    WHITELIST_SIZE,
)
from hebsimp.records import AnalyzedSentence
from hebsimp.runtime import detect_device, set_seed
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


def print_ranks(ranked: list[tuple[str, int]], first: int, last: int) -> None:
    """Print rank, lemma and count for ranks first..last."""
    print(f"\nRanks {first}-{last}:")
    for rank in range(first, min(last, len(ranked)) + 1):
        lemma, count = ranked[rank - 1]
        print(f"  {rank:>5}  {count:>7}  {lemma}")


def print_report(analyzed: list[AnalyzedSentence]) -> None:
    """Print the Step 1 report numbers."""
    whitelist = load_whitelist(WHITELIST_PATH)
    ranked = ranked_lemmas(count_content_lemmas(analyzed))
    print(f"\nDistinct content lemmas: {len(ranked):,}")
    print_ranks(ranked, *REPORT_TOP_RANKS)
    print_ranks(ranked, *REPORT_CUTOFF_RANKS)

    stats = measure_coverage(analyzed, whitelist)
    print(f"\nContent-word tokens (not names): {stats.content_tokens:,}")
    print(f"  with no lemma from the analyzer: {stats.blank_share:.1%}")
    print(
        f"  covered by the whitelist (of those with a lemma): {stats.covered_share:.1%}"
    )

    needing = 0
    for sentence in analyzed:
        if needs_simplifying(sentence, whitelist):
            needing += 1
    print(f"\nSentences that need simplifying: {needing / len(analyzed):.1%}")

    print(f"\n{REPORT_EXAMPLE_COUNT} random sentences and their off-list lemmas:")
    for sentence in pick_random(analyzed, REPORT_EXAMPLE_COUNT, RANDOM_SEED):
        print(f"\n  {sentence.text}")
        print(f"    off-list: {', '.join(offlist_lemmas(sentence, whitelist)) or '-'}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--sample-size", type=int, help="sentences to analyze")
    parser.add_argument(
        "--force",
        action="store_true",
        help="rebuild: delete the analysis cache and overwrite the outputs",
    )
    args = parser.parse_args()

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

    print_report(analyzed)


if __name__ == "__main__":
    main()
