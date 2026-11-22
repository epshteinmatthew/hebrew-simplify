"""Step 3 pilot: try each (model, variant) on a small sample and compare.

Each call's result is appended to data/pilot_raw.jsonl as soon as it
arrives, so a crash loses nothing and a rerun only makes the missing calls.
Outputs are then validated, and each combination is summarized.

Example:
    jobs = make_jobs(sample, PILOT_MODELS, PROMPT_VARIANTS)
    run_jobs(jobs, ...)            # writes data/pilot_raw.jsonl
    summarize(evaluate(...), ...)  ->  one ComboSummary per combination
"""

import threading
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from hebsimp.claude_client import GenerationResult, cost_usd
from hebsimp.config import DATA_DIR, LENGTH_BUCKETS, PASS_RATE_TIE, REPORTS_DIR
from hebsimp.hebrew_text import count_words
from hebsimp.jsonl_io import append_jsonl, read_jsonl
from hebsimp.records import SourceSentence
from hebsimp.sources import bucket_index
from hebsimp.validator import validate_many
from hebsimp.whitelist import pick_random


def pilot_raw_path(round_number: int) -> Path:
    """Return where one pilot round's calls are saved: 1 -> pilot_raw_round1.jsonl."""
    return DATA_DIR / f"pilot_raw_round{round_number}.jsonl"


def pilot_review_path(round_number: int) -> Path:
    return REPORTS_DIR / f"pilot_review_round{round_number}.csv"


# Only this stop reason counts as a finished generation.
FINISHED_STOP_REASON = "end_turn"

# The user-message variant without hard words; preferred on a tie.
PLAIN_VARIANT = "plain"

GenerateFunction = Callable[[str, str, SourceSentence], GenerationResult]


@dataclass(frozen=True)
class Job:
    """One pilot call: a source through one model with one variant."""

    source_id: str
    model: str
    variant: str


@dataclass(frozen=True)
class Outcome:
    """A pilot call's result after validation."""

    job: Job
    result: GenerationResult
    passed: bool
    reasons: list[str]
    similarity: float | None


# --- Sampling and jobs --------------------------------------------------------


def bucket_shares(size: int) -> list[int]:
    """Split size over the buckets as evenly as possible: 200 -> [67, 67, 66]."""
    base, extra = divmod(size, len(LENGTH_BUCKETS))
    shares = []
    for index in range(len(LENGTH_BUCKETS)):
        shares.append(base + (1 if index < extra else 0))
    return shares


def sample_pilot_sources(
    records: list[SourceSentence], size: int, seed: int
) -> list[SourceSentence]:
    """Return size records stratified by length bucket, in id order."""
    sample = []
    for index, share in enumerate(bucket_shares(size)):
        in_bucket = []
        for record in records:
            if bucket_index(record.n_words) == index:
                in_bucket.append(record)
        sample.extend(pick_random(in_bucket, share, seed))
    return sorted(sample, key=lambda record: record.id)


def make_jobs(
    sources: list[SourceSentence], models: tuple, variants: tuple
) -> list[Job]:
    """Return one job per (source, model, variant)."""
    jobs = []
    for source in sources:
        for model in models:
            for variant in variants:
                jobs.append(Job(source.id, model, variant))
    return jobs


# --- Running ------------------------------------------------------------------


def raw_record(job: Job, result: GenerationResult) -> dict:
    """Return the pilot_raw.jsonl line for one finished call."""
    return {
        "source_id": job.source_id,
        "model": job.model,
        "variant": job.variant,
        "text": result.text,
        "stop_reason": result.stop_reason,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "cache_read_input_tokens": result.cache_read_input_tokens,
        "cache_creation_input_tokens": result.cache_creation_input_tokens,
    }


def load_raw(path: Path) -> dict[Job, GenerationResult]:
    """Return the calls already made, keyed by job."""
    if not path.exists():
        return {}
    done = {}
    for data in read_jsonl(path):
        job = Job(data["source_id"], data["model"], data["variant"])
        done[job] = GenerationResult(
            text=data["text"],
            stop_reason=data["stop_reason"],
            input_tokens=data["input_tokens"],
            output_tokens=data["output_tokens"],
            cache_read_input_tokens=data["cache_read_input_tokens"],
            cache_creation_input_tokens=data["cache_creation_input_tokens"],
        )
    return done


def run_jobs(
    jobs: list[Job],
    sources_by_id: dict[str, SourceSentence],
    generate: GenerateFunction,
    raw_path: Path,
    threads: int,
) -> list[str]:
    """Run the jobs not yet in raw_path; return an error line per failed call.

    A call that raises (after the SDK's own retries) is not written, so a
    rerun tries it again.
    """
    done = load_raw(raw_path)
    pending = [job for job in jobs if job not in done]
    print(f"{len(done):,} calls already made, {len(pending):,} to make.")
    lock = threading.Lock()
    errors = []
    with ThreadPoolExecutor(max_workers=threads) as pool:
        futures = {}
        for job in pending:
            source = sources_by_id[job.source_id]
            futures[pool.submit(generate, job.model, job.variant, source)] = job
        for future in as_completed(futures):
            job = futures[future]
            try:
                result = future.result()
            except Exception as error:  # noqa: BLE001 - reported, rerun retries
                errors.append(f"{job}: {type(error).__name__}: {error}")
                continue
            with lock:
                append_jsonl(raw_path, raw_record(job, result))
    return errors


# --- Evaluation -----------------------------------------------------------------


def evaluate(
    jobs: list[Job],
    results: dict[Job, GenerationResult],
    sources_by_id: dict[str, SourceSentence],
    validate_function=validate_many,
) -> list[Outcome]:
    """Validate every finished output; unfinished ones fail with their stop reason."""
    finished = []
    outcomes = {}
    for job in jobs:
        result = results[job]
        if result.stop_reason == FINISHED_STOP_REASON:
            finished.append(job)
        else:
            reason = f"STOP_{str(result.stop_reason).upper()}"
            outcomes[job] = Outcome(job, result, False, [reason], None)
    pairs = []
    for job in finished:
        pairs.append((sources_by_id[job.source_id].text, results[job].text))
    for job, validation in zip(finished, validate_function(pairs), strict=True):
        reasons = [failure.reason.value for failure in validation.failures]
        outcomes[job] = Outcome(
            job, results[job], validation.passed, reasons, validation.similarity
        )
    return [outcomes[job] for job in jobs]


# --- Summary ------------------------------------------------------------------


@dataclass(frozen=True)
class ComboSummary:
    """The pilot numbers for one (model, variant) combination."""

    model: str
    variant: str
    calls: int
    pass_rate: float
    reasons: Counter[str]
    mean_similarity: float
    mean_length_ratio: float
    mean_input_tokens: float
    mean_output_tokens: float
    # Projected cost of the full run at batch prices (US dollars), with the
    # pilot's cache hits, and with no cache hits at all.
    projected_cost_usd: float
    projected_cost_no_cache_usd: float


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def uncached(result: GenerationResult) -> GenerationResult:
    """Return the same usage with every cached token billed as plain input."""
    all_input = (
        result.input_tokens
        + result.cache_read_input_tokens
        + result.cache_creation_input_tokens
    )
    return GenerationResult(
        result.text, result.stop_reason, all_input, result.output_tokens, 0, 0
    )


def summarize_combo(
    outcomes: list[Outcome],
    sources_by_id: dict[str, SourceSentence],
    full_run_size: int,
) -> ComboSummary:
    """Return the summary of the outcomes of one combination."""
    job = outcomes[0].job
    reasons: Counter[str] = Counter()
    ratios = []
    for outcome in outcomes:
        reasons.update(outcome.reasons)
        source_words = sources_by_id[outcome.job.source_id].n_words
        ratios.append(count_words(outcome.result.text) / source_words)
    results = [outcome.result for outcome in outcomes]
    costs = [cost_usd(result, job.model, batch=True) for result in results]
    no_cache = [cost_usd(uncached(result), job.model, batch=True) for result in results]
    return ComboSummary(
        model=job.model,
        variant=job.variant,
        calls=len(outcomes),
        pass_rate=mean([1.0 if outcome.passed else 0.0 for outcome in outcomes]),
        reasons=reasons,
        mean_similarity=mean(
            [o.similarity for o in outcomes if o.similarity is not None]
        ),
        mean_length_ratio=mean(ratios),
        mean_input_tokens=mean([uncached(r).input_tokens for r in results]),
        mean_output_tokens=mean([r.output_tokens for r in results]),
        projected_cost_usd=mean(costs) * full_run_size,
        projected_cost_no_cache_usd=mean(no_cache) * full_run_size,
    )


def summarize(
    outcomes: list[Outcome],
    sources_by_id: dict[str, SourceSentence],
    full_run_size: int,
) -> list[ComboSummary]:
    """Return one summary per (model, variant), in first-seen order."""
    groups: dict[tuple[str, str], list[Outcome]] = {}
    for outcome in outcomes:
        key = (outcome.job.model, outcome.job.variant)
        groups.setdefault(key, []).append(outcome)
    summaries = []
    for group in groups.values():
        summaries.append(summarize_combo(group, sources_by_id, full_run_size))
    return summaries


def model_costs(summaries: list[ComboSummary]) -> dict[str, float]:
    """Return each model's cheapest projected cost over its variants (USD)."""
    costs: dict[str, float] = {}
    for summary in summaries:
        cost = summary.projected_cost_usd
        costs[summary.model] = min(cost, costs.get(summary.model, cost))
    return costs


def choose_combo(summaries: list[ComboSummary]) -> ComboSummary:
    """Return the combination with the highest pass rate (PLAN_FINAL rule).

    Pass rates within PASS_RATE_TIE (fraction) of the best count as tied;
    among those the cheaper model wins, then the plain variant.
    """
    best_rate = max(summary.pass_rate for summary in summaries)
    costs = model_costs(summaries)
    tied = []
    for summary in summaries:
        if best_rate - summary.pass_rate <= PASS_RATE_TIE:
            plain_first = 0 if summary.variant == PLAIN_VARIANT else 1
            tied.append((costs[summary.model], plain_first, summary))
    return min(tied, key=lambda entry: entry[:2])[2]


# --- Review CSV -----------------------------------------------------------------


def review_header(combos: list[tuple[str, str]]) -> list[str]:
    header = ["id", "n_words", "source"]
    for model, variant in combos:
        prefix = f"{model}/{variant}"
        header += [
            f"{prefix} output",
            f"{prefix} passed",
            f"{prefix} reasons",
            f"{prefix} similarity",
        ]
    return header


def review_rows(
    outcomes: list[Outcome], sources: list[SourceSentence], combos: list
) -> list[list]:
    """Return one row per source with every combination's output and verdict."""
    by_key = {}
    for outcome in outcomes:
        job = outcome.job
        by_key[(job.source_id, job.model, job.variant)] = outcome
    rows = []
    for source in sources:
        row = [source.id, source.n_words, source.text]
        for model, variant in combos:
            outcome = by_key[(source.id, model, variant)]
            similarity = (
                "" if outcome.similarity is None else f"{outcome.similarity:.3f}"
            )
            row += [
                outcome.result.text,
                "y" if outcome.passed else "n",
                ", ".join(outcome.reasons),
                similarity,
            ]
        rows.append(row)
    return rows
