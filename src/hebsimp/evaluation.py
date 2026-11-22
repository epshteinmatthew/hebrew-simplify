"""Metrics and the system comparison for the final evaluation (B8).

Each system turns source sentences into outputs. Its outputs are saved,
then scored by the metric functions below, overall and per length bucket.
Scoring reads only the saved outputs, so results can be recomputed on CPU
later (--rescore), for example once the gold set is written.

Example:
    outputs = run_system("copy", sources)
    score_outputs(outputs, verdicts, references={})
    ->  {"pass_rate": 0.0, "share_unchanged": 1.0, ...}

Terms (hard word, length bucket) are defined in docs/GLOSSARY.md.
"""

import random
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from hebsimp.config import (
    LENGTH_BUCKETS,
    RANDOM_SEED,
    REPORTS_DIR,
)
from hebsimp.csv_io import read_csv_rows
from hebsimp.hebrew_text import count_words, normalize_for_dedup
from hebsimp.jsonl_io import read_jsonl
from hebsimp.records import FailureReason, SourceSentence, ValidationResult
from hebsimp.sources import GOLD_SOURCES_PATH, SOURCES_PATH, bucket_index

OUTPUTS_DIR = REPORTS_DIR / "outputs"
SYSTEM_NAMES = (
    "copy",
    "fallback_only",
    "seq2seq_only",
    "seq2seq_hybrid",
    "llm_only",
    "llm_hybrid",
    "teacher",
)
HYBRID_SYSTEMS = ("seq2seq_hybrid", "llm_hybrid")
# Systems whose outputs go in the blind human rating sheet.
RATED_SYSTEMS = ("fallback_only", "seq2seq_hybrid", "llm_hybrid")
DATASETS = ("dev", "test", "gold")


@dataclass(frozen=True)
class EvalSource:
    """One sentence to simplify, with a hand-written reference if it has one."""

    dataset: str
    id: str
    text: str
    n_words: int
    reference: str | None = None


@dataclass(frozen=True)
class SystemOutput:
    """One system's output for one source (a line of reports/outputs/<system>.jsonl)."""

    system: str
    dataset: str
    id: str
    source: str
    output: str
    n_words: int
    # The ladder rung, for hybrid systems; None otherwise.
    path: str | None
    seconds: float


# --- Evaluation data ------------------------------------------------------------


def load_sources() -> list[SourceSentence]:
    if not SOURCES_PATH.exists():
        raise FileNotFoundError(f"{SOURCES_PATH} not found. Unpack gpu_bundle.tar.gz.")
    return [SourceSentence(**data) for data in read_jsonl(SOURCES_PATH)]


def sample_split(
    records: list[SourceSentence], split: str, size: int, seed: int
) -> list[SourceSentence]:
    """Return a seeded sample of size sources from one split, in id order."""
    in_split = [record for record in records if record.split == split]
    chosen = random.Random(seed).sample(in_split, min(size, len(in_split)))
    return sorted(chosen, key=lambda record: record.id)


def gold_sources() -> list[EvalSource]:
    """Return the gold rows whose simple column has been filled in by hand."""
    if not GOLD_SOURCES_PATH.exists():
        return []
    sources = []
    for row in read_csv_rows(GOLD_SOURCES_PATH):
        reference = row["simple"].strip()
        if reference:
            source = row["source"]
            sources.append(
                EvalSource("gold", row["id"], source, count_words(source), reference)
            )
    return sources


def evaluation_sources(size: int, seed: int) -> list[EvalSource]:
    """Return dev and test samples of the given size, then the filled gold rows."""
    records = load_sources()
    sources = []
    for split in ("dev", "test"):
        for record in sample_split(records, split, size, seed):
            sources.append(EvalSource(split, record.id, record.text, record.n_words))
    return sources + gold_sources()


# --- Running a system -------------------------------------------------------------

# sentences -> (outputs, paths); a path is None for systems without a ladder.
SystemFunction = Callable[[list[str]], tuple[list[str], list[str | None]]]


def run_system(
    name: str, sources: list[EvalSource], function: SystemFunction
) -> list[SystemOutput]:
    """Run one system on each dataset in turn and time it per sentence."""
    outputs = []
    for dataset in DATASETS:
        batch = [source for source in sources if source.dataset == dataset]
        if not batch:
            continue
        started = time.monotonic()
        texts, paths = function([source.text for source in batch])
        seconds = (time.monotonic() - started) / len(batch)
        for source, text, path in zip(batch, texts, paths, strict=True):
            outputs.append(
                SystemOutput(
                    name,
                    dataset,
                    source.id,
                    source.text,
                    text,
                    source.n_words,
                    path,
                    round(seconds, 4),
                )
            )
    return outputs


def output_path(system: str) -> Path:
    return OUTPUTS_DIR / f"{system}.jsonl"


def load_outputs(system: str) -> list[SystemOutput]:
    return [SystemOutput(**data) for data in read_jsonl(output_path(system))]


# --- Metrics: each takes one system's outputs for one group of sources ------------


def pass_rate(verdicts: list[ValidationResult]) -> float:
    """Share of outputs the validator accepts. Higher is better."""
    return mean([1.0 if verdict.passed else 0.0 for verdict in verdicts])


def mean_similarity(verdicts: list[ValidationResult]) -> float:
    """Mean LaBSE similarity to the source. Higher means meaning is better kept."""
    return mean([verdict.similarity for verdict in verdicts])


def share_unchanged(outputs: list[SystemOutput]) -> float:
    """Share of outputs equal to their source. Lower means the system did more."""
    unchanged = []
    for output in outputs:
        same = normalize_for_dedup(output.source) == normalize_for_dedup(output.output)
        unchanged.append(1.0 if same else 0.0)
    return mean(unchanged)


def hard_words_remaining(verdicts: list[ValidationResult]) -> float:
    """Mean off-list lemmas left per output. Lower means simpler vocabulary."""
    counts = []
    for verdict in verdicts:
        count = 0
        for failure in verdict.failures:
            if failure.reason == FailureReason.OFF_LIST_LEMMA:
                count = len(failure.detail.split(", "))
        counts.append(float(count))
    return mean(counts)


def length_ratio(outputs: list[SystemOutput]) -> float:
    """Mean output words / source words. Near 1 keeps length; above 1.3 adds text."""
    ratios = []
    for output in outputs:
        ratios.append(count_words(output.output) / max(count_words(output.source), 1))
    return mean(ratios)


def seconds_per_sentence(outputs: list[SystemOutput]) -> float:
    """Mean generation time per sentence (seconds). Lower is faster."""
    return mean([output.seconds for output in outputs])


def path_distribution(outputs: list[SystemOutput]) -> dict[str, float]:
    """Share of outputs per ladder rung (hybrid systems only)."""
    counts = Counter(output.path for output in outputs if output.path is not None)
    total = sum(counts.values())
    return {path: count / total for path, count in sorted(counts.items())}


def sari_score(outputs: list[SystemOutput], references: dict[str, str]) -> float | None:
    """SARI against hand-written references (0-100). Higher is better.

    SARI rewards words correctly kept, added and deleted relative to the
    source and the reference. None when no output has a reference.
    """
    scored = [output for output in outputs if output.id in references]
    if not scored:
        return None
    import evaluate

    sari = evaluate.load("sari")
    result = sari.compute(
        sources=[output.source for output in scored],
        predictions=[output.output for output in scored],
        references=[[references[output.id]] for output in scored],
    )
    return float(result["sari"])


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


# --- Scoring a system ----------------------------------------------------------------


def score_group(
    outputs: list[SystemOutput],
    verdicts: list[ValidationResult],
    references: dict[str, str],
) -> dict:
    """Return every metric for one group of outputs (with their verdicts)."""
    return {
        "count": len(outputs),
        "pass_rate": pass_rate(verdicts),
        "mean_similarity": mean_similarity(verdicts),
        "share_unchanged": share_unchanged(outputs),
        "hard_words_remaining": hard_words_remaining(verdicts),
        "length_ratio": length_ratio(outputs),
        "sari": sari_score(outputs, references),
        "seconds_per_sentence": seconds_per_sentence(outputs),
        "paths": path_distribution(outputs),
    }


def bucket_label(n_words: int) -> str:
    index = bucket_index(n_words)
    if index is None:
        return "other"
    low, high = LENGTH_BUCKETS[index]
    return f"{low}-{high}"


def score_system(
    outputs: list[SystemOutput],
    verdicts: list[ValidationResult],
    references: dict[str, str],
) -> dict[str, dict]:
    """Return metrics per dataset, and per dataset and length bucket."""
    groups: dict[str, list[int]] = {}
    for index, output in enumerate(outputs):
        groups.setdefault(output.dataset, []).append(index)
        key = f"{output.dataset} {bucket_label(output.n_words)}"
        groups.setdefault(key, []).append(index)
    scores = {}
    for key, indexes in groups.items():
        group_outputs = [outputs[i] for i in indexes]
        group_verdicts = [verdicts[i] for i in indexes]
        scores[key] = score_group(group_outputs, group_verdicts, references)
    return scores


def gold_references() -> dict[str, str]:
    return {source.id: source.reference for source in gold_sources()}


def human_rating_sources(
    outputs_by_system: dict[str, list[SystemOutput]], size: int
) -> list[str]:
    """Return a seeded sample of test ids that every rated system has output for."""
    shared = None
    for outputs in outputs_by_system.values():
        ids = {output.id for output in outputs if output.dataset == "test"}
        shared = ids if shared is None else shared & ids
    pool = sorted(shared or [])
    return sorted(random.Random(RANDOM_SEED).sample(pool, min(size, len(pool))))


# --- The fallback on its own (gpu_4_eval_fallback.py) --------------------------------


def share(part: int, whole: int) -> str:
    return f"{part} ({part / max(whole, 1):.1%})"


def fallback_report_lines(
    results: list, verdicts: list[ValidationResult], seconds: float
) -> list[str]:
    """Return the fallback evaluation report for SubstitutionResults and verdicts."""
    replaced = sum(len(result.changes) for result in results)
    hard = replaced + sum(len(result.remaining_hard_words) for result in results)
    changed = sum(1 for result in results if result.changes)
    passing = sum(1 for verdict in verdicts if verdict.passed)
    rejections: Counter[str] = Counter()
    for result in results:
        rejections.update(result.rejections)
    lines = [
        "# Fallback evaluation",
        "",
        f"- Dev sources: {len(results)}",
        f"- Hard words: {hard}, replaced: {share(replaced, hard)}",
        f"- Sentences with at least one change: {share(changed, len(results))}",
        f"- Sentences passing the validator: {share(passing, len(results))}",
        f"- Seconds per sentence: {seconds:.2f}",
        "",
        "## Why candidates were rejected",
        "",
    ]
    for reason, count in rejections.most_common():
        lines.append(f"- {reason}: {count:,}")
    return lines


def fallback_review_row(record, result, verdict: ValidationResult) -> list:
    changes = "; ".join(f"{c.old_word} -> {c.new_word}" for c in result.changes)
    reasons = ", ".join(failure.reason.value for failure in verdict.failures)
    passed = "y" if verdict.passed else "n"
    return [record.id, record.text, result.text, changes, passed, reasons]
