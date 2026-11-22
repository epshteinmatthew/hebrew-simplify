"""Step 5: clean the raw outputs, reject the bad ones, keep the valid pairs.

Cheap checks run first, each with its own reason, then the validator, then
deduplication on the normalized output. Outputs are never repaired: one
that holds an explanation or a list is rejected, not trimmed.

Example:
    clean_output('"<sentence>X.</sentence>"')  ->  "X."
    precheck_reason({"stop_reason": "max_tokens", ...}, "X.")  ->  "STOP_REASON"
"""

import hashlib
import random
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from hebsimp.config import DATA_DIR
from hebsimp.hebrew_text import normalize_for_dedup
from hebsimp.jsonl_io import append_jsonl_many, read_jsonl, to_json_dict
from hebsimp.records import Failure, FailureReason, SourceSentence, ValidationResult
from hebsimp.validator import validate_many

# Quote characters that may wrap a whole output: ASCII, Hebrew gershayim,
# and curly quotes.
WRAPPING_QUOTES = (('"', '"'), ("'", "'"), ("״", "״"), ("“", "”"))
WRAPPING_TAGS = (("<sentence>", "</sentence>"), ("<simple>", "</simple>"))
FINISHED_STOP_REASON = "end_turn"

# Reasons given before the validator runs, and after it.
STOP_REASON = "STOP_REASON"
EMPTY_OUTPUT = "EMPTY_OUTPUT"
DUPLICATE_OUTPUT = "DUPLICATE_OUTPUT"


def strip_wrapper(text: str, pairs: tuple) -> str:
    """Remove one wrapping pair from text if it starts and ends with one."""
    for opening, closing in pairs:
        long_enough = len(text) > len(opening) + len(closing)
        wrapped = text.startswith(opening) and text.endswith(closing)
        if long_enough and wrapped:
            return text[len(opening) : -len(closing)].strip()
    return text


def clean_output(text: str) -> str:
    """Strip whitespace, then wrapping tags and quotes. Nothing else."""
    cleaned = text.strip()
    cleaned = strip_wrapper(cleaned, WRAPPING_TAGS)
    cleaned = strip_wrapper(cleaned, WRAPPING_QUOTES)
    return strip_wrapper(cleaned, WRAPPING_TAGS)


def precheck_reason(raw: dict, output: str) -> str | None:
    """Return why the pair is rejected before validation, or None."""
    if raw["stop_reason"] != FINISHED_STOP_REASON:
        return STOP_REASON
    if not output:
        return EMPTY_OUTPUT
    return None


def pairs_path(split: str) -> Path:
    """Return where one split's valid pairs go: "train" -> pairs_train.jsonl."""
    return DATA_DIR / f"pairs_{split}.jsonl"


def pair_base(raw: dict, output: str, source: SourceSentence) -> dict:
    return {
        "id": raw["id"],
        "article_id": source.article_id,
        "n_words": source.n_words,
        "split": source.split,
        "source": raw["source"],
        "output": output,
    }


def filter_pairs(
    raw_records: list[dict],
    sources_by_id: dict[str, SourceSentence],
    validate_function: Callable = validate_many,
) -> tuple[list[dict], list[dict]]:
    """Return (valid pairs with similarity, rejected pairs with every reason)."""
    valid, rejected, to_validate = [], [], []
    for raw in raw_records:
        output = clean_output(raw["output"])
        record = pair_base(raw, output, sources_by_id[raw["id"]])
        reason = precheck_reason(raw, output)
        if reason is None:
            to_validate.append(record)
        else:
            rejected.append({**record, "reasons": [reason]})
    pairs = [(record["source"], record["output"]) for record in to_validate]
    for record, result in zip(to_validate, validate_function(pairs), strict=True):
        if result.passed:
            valid.append({**record, "similarity": round(result.similarity, 4)})
        else:
            reasons = [failure.reason.value for failure in result.failures]
            rejected.append({**record, "reasons": reasons})
    unique, duplicates = deduplicate(valid)
    return unique, rejected + duplicates


def deduplicate(valid: list[dict]) -> tuple[list[dict], list[dict]]:
    """Keep the first pair of each normalized output (in id order)."""
    seen = set()
    unique, duplicates = [], []
    for record in sorted(valid, key=lambda record: record["id"]):
        key = normalize_for_dedup(record["output"])
        if key in seen:
            duplicates.append({**record, "reasons": [DUPLICATE_OUTPUT]})
            continue
        seen.add(key)
        unique.append(record)
    return unique, duplicates


def rejection_histogram(rejected: list[dict]) -> Counter[str]:
    """Return how often each reason appears (a pair can have several)."""
    counts: Counter[str] = Counter()
    for record in rejected:
        counts.update(record["reasons"])
    return counts


# --- Audit ----------------------------------------------------------------------

AUDIT_COLUMNS = ("meaning_ok", "simple_ok", "fluent_ok")
AUDIT_HEADER = ["id", "source", "output", "similarity", *AUDIT_COLUMNS]


def audit_rows(valid: list[dict], size: int, seed: int) -> list[list]:
    """Return size random valid pairs with empty y/n columns to fill in."""
    sample = random.Random(seed).sample(valid, min(size, len(valid)))
    rows = []
    for record in sorted(sample, key=lambda record: record["id"]):
        rows.append(
            [record["id"], record["source"], record["output"], record["similarity"]]
            + [""] * len(AUDIT_COLUMNS)
        )
    return rows


def wilson_interval(errors: int, total: int, z: float) -> tuple[float, float]:
    """Return the Wilson score interval for an error rate errors/total.

    Unlike rate +- z*sd, it stays inside 0-1 when errors are few.
    """
    if total == 0:
        return 0.0, 1.0
    rate = errors / total
    denominator = 1 + z * z / total
    centre = (rate + z * z / (2 * total)) / denominator
    half = z * ((rate * (1 - rate) / total + z * z / (4 * total * total)) ** 0.5)
    half /= denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def audit_error_counts(rows: list[dict]) -> dict[str, tuple[int, int]]:
    """Return (errors, answered) per audit column; only y and n count."""
    counts = {}
    for column in AUDIT_COLUMNS:
        answers = [row[column].strip().lower() for row in rows]
        answered = [answer for answer in answers if answer in ("y", "n")]
        counts[column] = (answered.count("n"), len(answered))
    return counts


# --- Cached validation --------------------------------------------------------


def pair_key(source: str, output: str) -> str:
    """Return a fixed-length key for one (source, output) pair."""
    joined = source + "\x00" + output
    return hashlib.sha1(joined.encode("utf-8")).hexdigest()


def result_to_dict(key: str, result: ValidationResult) -> dict:
    return {"key": key, **to_json_dict(result)}


def result_from_dict(data: dict) -> ValidationResult:
    failures = []
    for failure in data["failures"]:
        failures.append(Failure(FailureReason(failure["reason"]), failure["detail"]))
    return ValidationResult(data["passed"], failures, data["similarity"])


def load_validation_cache(cache_path: Path) -> dict[str, ValidationResult]:
    """Return the saved results by pair key, or nothing."""
    cached = {}
    if cache_path.exists():
        for data in read_jsonl(cache_path):
            cached[data["key"]] = result_from_dict(data)
    return cached


def validate_and_save(
    pairs: list[tuple[str, str]], cache_path: Path, cached: dict
) -> None:
    """Validate pairs and append each result to the cache file."""
    lines = []
    for (source, output), result in zip(pairs, validate_many(pairs), strict=True):
        key = pair_key(source, output)
        cached[key] = result
        lines.append(result_to_dict(key, result))
    append_jsonl_many(cache_path, lines)


def make_cached_validator(cache_path: Path, chunk_size: int) -> Callable:
    """Return a validate_many that saves every chunk, so a rerun resumes.

    Validating 30,000 pairs on CPU takes hours; an interruption should not
    throw that work away.
    """

    def validate(pairs: list[tuple[str, str]]) -> list[ValidationResult]:
        cached = load_validation_cache(cache_path)
        keys = [pair_key(source, output) for source, output in pairs]
        missing = []
        for pair, key in zip(pairs, keys, strict=True):
            if key not in cached:
                missing.append(pair)
        print(f"Validation: {len(pairs) - len(missing):,} cached, {len(missing):,} new")
        for start in range(0, len(missing), chunk_size):
            validate_and_save(missing[start : start + chunk_size], cache_path, cached)
            print(f"Validated {min(start + chunk_size, len(missing)):,} new pairs")
        return [cached[key] for key in keys]

    return validate
