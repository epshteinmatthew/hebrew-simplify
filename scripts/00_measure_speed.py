"""Step 0: measure how fast the analyzer and LaBSE run here, and project run times.

Loads dicta-il/dictabert-joint, analyzes the sentences in
tests/fixtures/smoke_sentences.txt and saves the raw, unmodified output to
docs/analyzer_raw_example.json (full mode, only if missing or with
--force). Then times the analyzer and LaBSE on real Wikipedia sentences and
projects the run times of scripts 01, 02 and 05 at the FULL sizes.
Writes reports/speed.md.

Usage:
    uv run python scripts/00_measure_speed.py [--force]
"""

import json
import time
from itertools import islice
from pathlib import Path

from hebsimp.analyzer import analyze_raw, load_analyzer
from hebsimp.cli import make_parser, print_mode, write_report
from hebsimp.config import (
    ANALYZER_BATCH_SIZE,
    DOCS_DIR,
    FIXTURES_DIR,
    FULL,
    REHEARSAL,
    SIZES,
    WHITELIST_SEED_OFFSET,
)
from hebsimp.device import detect_device, set_seed
from hebsimp.validator import get_similarity_model
from hebsimp.wikipedia import iter_clean_sentences, load_shuffled_articles

SMOKE_SENTENCES_PATH = FIXTURES_DIR / "smoke_sentences.txt"
RAW_EXAMPLE_PATH = DOCS_DIR / "analyzer_raw_example.json"
# Sentences analyzed per source kept in the real Step 2 run (50,041 analyzed
# for 30,000 kept, from data/sources_checkpoint.json, 2026-11-21).
ANALYZED_PER_KEPT_SOURCE = 1.67
SECONDS_PER_HOUR = 3600


def read_sentences(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip()]


def save_raw_example(analyzer, force: bool) -> None:
    """Save the raw analyzer output for the smoke sentences (full mode only)."""
    if REHEARSAL or (RAW_EXAMPLE_PATH.exists() and not force):
        return
    raw_output = analyze_raw(analyzer, read_sentences(SMOKE_SENTENCES_PATH))
    RAW_EXAMPLE_PATH.write_text(
        json.dumps(raw_output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved the raw analyzer output to {RAW_EXAMPLE_PATH}")


def wikipedia_sample(count: int) -> list[str]:
    articles = load_shuffled_articles(WHITELIST_SEED_OFFSET)
    return [item.text for item in islice(iter_clean_sentences(articles), count)]


def analyzer_rate(analyzer, sentences: list[str]) -> float:
    """Return sentences per second, after a warm-up batch."""
    analyze_raw(analyzer, sentences[:ANALYZER_BATCH_SIZE])
    started = time.perf_counter()
    for start in range(0, len(sentences), ANALYZER_BATCH_SIZE):
        analyze_raw(analyzer, sentences[start : start + ANALYZER_BATCH_SIZE])
    return len(sentences) / (time.perf_counter() - started)


def labse_rate(sentences: list[str]) -> float:
    model = get_similarity_model()
    model.encode(sentences[:ANALYZER_BATCH_SIZE])
    started = time.perf_counter()
    model.encode(sentences)
    return len(sentences) / (time.perf_counter() - started)


def projection_lines(analyzer_per_second: float, labse_per_second: float) -> list[str]:
    """Return a table of projected full-size run times (hours)."""
    sources = FULL.sources_per_bucket * 3
    rows = [
        (
            "01_build_whitelist",
            FULL.whitelist_sample_sentences_cpu / analyzer_per_second,
        ),
        (
            "02_collect_sources",
            sources * ANALYZED_PER_KEPT_SOURCE / analyzer_per_second,
        ),
        (
            "05_filter_pairs",
            2 * sources / analyzer_per_second + 2 * sources / labse_per_second,
        ),
    ]
    lines = ["| script | projected hours |", "|---|---|"]
    for name, seconds in rows:
        lines.append(f"| {name} | {seconds / SECONDS_PER_HOUR:.1f} |")
    return lines


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument(
        "--force", action="store_true", help="overwrite docs/analyzer_raw_example.json"
    )
    args = parser.parse_args()
    print_mode()
    set_seed()
    device = detect_device()
    analyzer = load_analyzer(device)
    save_raw_example(analyzer, args.force)

    sentences = wikipedia_sample(SIZES.speed_sample_sentences)
    analyzer_per_second = analyzer_rate(analyzer, sentences)
    labse_per_second = labse_rate(sentences)
    lines = [
        "# Speed",
        "",
        f"- Device: {device}",
        f"- Sentences timed: {len(sentences)} (real Wikipedia sentences)",
        f"- Analyzer: {analyzer_per_second:.1f} sentences/s "
        f"(batch size {ANALYZER_BATCH_SIZE})",
        f"- LaBSE: {labse_per_second:.1f} sentences/s",
        "",
        "Projected run times at the FULL sizes (analysis is cached on disk, so",
        "a rerun is much faster):",
        "",
        *projection_lines(analyzer_per_second, labse_per_second),
    ]
    print("\n".join(lines))
    write_report("speed.md", lines)


if __name__ == "__main__":
    main()
