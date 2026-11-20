"""Step 0: prove the Hebrew analyzer runs on this machine.

Loads dicta-il/dictabert-joint, analyzes the sentences in
tests/fixtures/smoke_sentences.txt, saves the raw output to
docs/analyzer_raw_example.json, and times 100 sentences.

Usage:
    uv run scripts/00_smoke_test.py [--force]
"""

import argparse
import json
import time
from pathlib import Path

from hebsimp.analyzer import analyze_raw, load_analyzer
from hebsimp.config import ANALYZER_BATCH_SIZE, DOCS_DIR, FIXTURES_DIR
from hebsimp.runtime import detect_device, set_seed

SMOKE_SENTENCES_PATH = FIXTURES_DIR / "smoke_sentences.txt"
RAW_EXAMPLE_PATH = DOCS_DIR / "analyzer_raw_example.json"
# Sentences in the timing run (count), as asked for by PLAN.md.
TIMING_SENTENCE_COUNT = 100


def read_sentences(path: Path) -> list[str]:
    """Return the non-empty lines of a fixture file."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip()]


def repeat_to_length(sentences: list[str], count: int) -> list[str]:
    """Cycle through sentences until there are count of them."""
    repeated = []
    while len(repeated) < count:
        repeated.append(sentences[len(repeated) % len(sentences)])
    return repeated


def save_raw_output(raw_output: list[dict], path: Path, force: bool) -> None:
    """Write the raw analyzer output as readable JSON, refusing to overwrite."""
    if path.exists() and not force:
        raise FileExistsError(f"{path} already exists. Pass --force to overwrite it.")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(".json.tmp")
    temp_path.write_text(
        json.dumps(raw_output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temp_path.replace(path)


def time_analysis(analyzer, sentences: list[str]) -> float:
    """Return seconds taken to analyze sentences in batches of ANALYZER_BATCH_SIZE."""
    start = time.perf_counter()
    for batch_start in range(0, len(sentences), ANALYZER_BATCH_SIZE):
        analyze_raw(
            analyzer, sentences[batch_start : batch_start + ANALYZER_BATCH_SIZE]
        )
    return time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--force", action="store_true", help="overwrite docs/analyzer_raw_example.json"
    )
    args = parser.parse_args()

    set_seed()
    device = detect_device()
    print(f"Device: {device}")

    load_start = time.perf_counter()
    analyzer = load_analyzer(device)
    print(f"Model loaded in {time.perf_counter() - load_start:.1f} s")

    sentences = read_sentences(SMOKE_SENTENCES_PATH)
    raw_output = analyze_raw(analyzer, sentences)
    save_raw_output(raw_output, RAW_EXAMPLE_PATH, args.force)
    print(f"Raw output for {len(sentences)} sentences saved to {RAW_EXAMPLE_PATH}")

    # Warm-up run so the timing below does not include one-off setup costs.
    analyze_raw(analyzer, sentences)
    timing_sentences = repeat_to_length(sentences, TIMING_SENTENCE_COUNT)
    seconds = time_analysis(analyzer, timing_sentences)
    print(
        f"Analyzed {TIMING_SENTENCE_COUNT} sentences in {seconds:.1f} s "
        f"({TIMING_SENTENCE_COUNT / seconds:.1f} sentences/s, "
        f"batch size {ANALYZER_BATCH_SIZE})"
    )


if __name__ == "__main__":
    main()
