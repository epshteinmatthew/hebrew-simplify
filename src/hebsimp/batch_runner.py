"""Step 4: simplify every source through the Message Batches API.

Every submitted batch is recorded in data/batches.json the moment it is
created, and no source id in that manifest is ever submitted again (except
once, in the retry round, for failures that may succeed on a second try).
That manifest is what stops a crash or a rerun from paying twice.

Results come back in any order, so they are matched by custom_id (the
source id), never by position.

Example:
    chunk(["a", "b", "c"], 2)  ->  [["a", "b"], ["c"]]
    handle_result(<succeeded result>, sources_by_id, batch_id)
    ->  ("pair", {"id": "he-000001", "source": "...", "output": "...", ...})
"""

import json
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from hebsimp.claude_client import (
    GenerationResult,
    cost_usd,
    record_spend,
    request_params,
    result_from_message,
)
from hebsimp.config import DATA_DIR, MODEL_PRICES_PER_MTOK, PROMPT_VARIANTS
from hebsimp.jsonl_io import (
    append_jsonl_many,
    read_jsonl,
    to_json_dict,
    write_jsonl_atomic,
    write_lines_atomic,
)
from hebsimp.prompt import (
    build_system_prompt,
    build_user_message,
    load_fewshot,
    prompt_sha256,
)
from hebsimp.records import SourceSentence

FROZEN_PROMPT_PATH = DATA_DIR / "prompt_frozen.json"
MANIFEST_PATH = DATA_DIR / "batches.json"
RAW_PAIRS_PATH = DATA_DIR / "raw_pairs.jsonl"
FAILURES_PATH = DATA_DIR / "generation_failures.jsonl"

# The one error type that will fail the same way on a retry.
INVALID_REQUEST_ERROR = "invalid_request_error"
RETRYABLE_RESULT_TYPES = ("expired", "errored")


# --- Frozen prompt ------------------------------------------------------------


@dataclass(frozen=True)
class FrozenPrompt:
    """The exact system prompt, model and variant every batch request uses."""

    model: str
    variant: str
    sha256: str
    system_prompt: str
    frozen_at: str


def freeze_prompt(model: str, variant: str, force: bool) -> FrozenPrompt:
    """Render the system prompt and save it with the model, variant and hash."""
    if model not in MODEL_PRICES_PER_MTOK:
        raise ValueError(f"No prices for {model!r} in MODEL_PRICES_PER_MTOK.")
    if variant not in PROMPT_VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; use one of {PROMPT_VARIANTS}.")
    system_prompt = build_system_prompt()
    frozen = FrozenPrompt(
        model=model,
        variant=variant,
        sha256=prompt_sha256(system_prompt),
        system_prompt=system_prompt,
        frozen_at=datetime.now(UTC).isoformat(),
    )
    text = json.dumps(to_json_dict(frozen), ensure_ascii=False, indent=1) + "\n"
    write_lines_atomic(FROZEN_PROMPT_PATH, [text], force)
    return frozen


def read_frozen_prompt() -> FrozenPrompt:
    """Return the frozen record without checking it against prompts/."""
    if not FROZEN_PROMPT_PATH.exists():
        raise FileNotFoundError(
            f"{FROZEN_PROMPT_PATH} not found. Run `04_generate.py freeze-prompt "
            "--model <model> --variant <variant>` first."
        )
    return FrozenPrompt(**json.loads(FROZEN_PROMPT_PATH.read_text(encoding="utf-8")))


def load_frozen_prompt() -> FrozenPrompt:
    """Return the frozen record, if the prompt files still match its hash."""
    frozen = read_frozen_prompt()
    if prompt_sha256(build_system_prompt()) != frozen.sha256:
        raise RuntimeError(
            "prompts/ changed since the prompt was frozen. Undo the change, or "
            "run `04_generate.py freeze-prompt --force` if no batch was sent yet."
        )
    return frozen


# --- Requests and manifest ------------------------------------------------------


def chunk(items: list, size: int) -> list[list]:
    """Split items into consecutive lists of at most size."""
    chunks = []
    for start in range(0, len(items), size):
        chunks.append(items[start : start + size])
    return chunks


def fewshot_source_ids(sources: dict[str, SourceSentence]) -> set[str]:
    """Return the ids of sources whose text is a few-shot example's source.

    Those are never sent for generation, so no example leaks into the data.
    """
    example_texts = {pair["source"] for pair in load_fewshot()}
    return {source_id for source_id, s in sources.items() if s.text in example_texts}


def build_request(
    source: SourceSentence, model: str, system_prompt: str, variant: str
) -> dict:
    """Return one batch request: custom_id plus the Messages API parameters."""
    message = build_user_message(source, variant)
    return {
        "custom_id": source.id,
        "params": request_params(model, system_prompt, message),
    }


def load_manifest(path: Path | None = None) -> list[dict]:
    """Return the recorded batches, oldest first."""
    # Looked up at call time, so tests can point MANIFEST_PATH elsewhere.
    path = path or MANIFEST_PATH
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def save_manifest(manifest: list[dict], path: Path | None = None) -> None:
    """Rewrite the manifest atomically."""
    path = path or MANIFEST_PATH
    text = json.dumps(manifest, ensure_ascii=False, indent=1) + "\n"
    write_lines_atomic(path, [text], force=True)


def submitted_ids(manifest: list[dict], retry: bool | None = None) -> set[str]:
    """Return the source ids in the manifest (only retry batches, or only first)."""
    ids = set()
    for entry in manifest:
        if retry is None or entry.get("retry", False) == retry:
            ids.update(entry["source_ids"])
    return ids


def check_not_submitted(ids: list[str], manifest: list[dict], retry: bool) -> None:
    """Raise if any id was already sent in a batch of the same round.

    A first-round id may be sent once more in the retry round; never twice.
    """
    already = submitted_ids(manifest, retry=retry) & set(ids)
    if not retry:
        already |= submitted_ids(manifest, retry=True) & set(ids)
    if already:
        example = sorted(already)[0]
        raise RuntimeError(
            f"{len(already)} source ids (e.g. {example}) were already submitted "
            f"in {MANIFEST_PATH}. Refusing to pay for them twice."
        )


def manifest_entry(
    batch_id: str, ids: list[str], model: str, digest: str, retry: bool
) -> dict:
    return {
        "batch_id": batch_id,
        "source_ids": ids,
        "model": model,
        "prompt_sha256": digest,
        "submitted_at": datetime.now(UTC).isoformat(),
        "retry": retry,
    }


def submit_chunk(client, requests: list[dict], manifest: list[dict], **entry) -> str:
    """Create one batch and record it in the manifest immediately."""
    ids = [request["custom_id"] for request in requests]
    check_not_submitted(ids, manifest, entry["retry"])
    batch = client.messages.batches.create(requests=requests)
    manifest.append(manifest_entry(batch.id, ids, **entry))
    save_manifest(manifest)
    return batch.id


# --- Results ------------------------------------------------------------------


def error_type(result) -> str | None:
    """Return the API error type of an errored result, e.g. invalid_request_error."""
    error = getattr(result.result, "error", None)
    inner = getattr(error, "error", None)
    return getattr(inner, "type", None) or getattr(error, "type", None)


def pair_record(
    source: SourceSentence, model: str, generated: GenerationResult
) -> dict:
    """Return the raw_pairs.jsonl line for one succeeded request."""
    return {
        "id": source.id,
        "source": source.text,
        "output": generated.text,
        "model": model,
        "stop_reason": generated.stop_reason,
        "input_tokens": generated.input_tokens,
        "output_tokens": generated.output_tokens,
        "cache_read_input_tokens": generated.cache_read_input_tokens,
        "cache_creation_input_tokens": generated.cache_creation_input_tokens,
    }


def handle_result(
    result, sources_by_id: dict[str, SourceSentence], entry: dict
) -> tuple[str, dict]:
    """Return ("pair", record) for a success, else ("failure", record)."""
    result_type = result.result.type
    if result_type == "succeeded":
        generated = result_from_message(result.result.message)
        source = sources_by_id[result.custom_id]
        return "pair", pair_record(source, entry["model"], generated)
    failure = {
        "id": result.custom_id,
        "batch_id": entry["batch_id"],
        "result_type": result_type,
        "error_type": error_type(result) if result_type == "errored" else None,
        "retry": entry.get("retry", False),
    }
    return "failure", failure


def written_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {record["id"] for record in read_jsonl(path)}


def store_results(
    results: Iterable, sources_by_id: dict[str, SourceSentence], entry: dict
) -> tuple[int, int]:
    """Append new results of one batch; skip ids already written.

    Records the cost of the new pairs in the spend ledger. Returns the
    number of pairs and failures written.
    """
    done_pairs = written_ids(RAW_PAIRS_PATH)
    done_failures = failure_keys()
    pairs, failures = [], []
    for result in results:
        kind, record = handle_result(result, sources_by_id, entry)
        if kind == "pair" and record["id"] not in done_pairs:
            pairs.append(record)
        key = (record["id"], record.get("batch_id"))
        if kind == "failure" and key not in done_failures:
            failures.append(record)
    append_jsonl_many(RAW_PAIRS_PATH, pairs)
    append_jsonl_many(FAILURES_PATH, failures)
    if pairs:
        # Only succeeded requests are billed.
        usd = 0.0
        for record in pairs:
            usd += cost_usd(usage_from_record(record), entry["model"], batch=True)
        record_spend("04_generate", entry["model"], usd, len(pairs))
    return len(pairs), len(failures)


def failure_keys() -> set[tuple[str, str]]:
    if not FAILURES_PATH.exists():
        return set()
    return {(r["id"], r["batch_id"]) for r in read_jsonl(FAILURES_PATH)}


def drop_recovered_failures() -> int:
    """Remove failures whose id later succeeded; return how many were removed.

    After this, every id is in exactly one of raw_pairs and the failures.
    """
    if not FAILURES_PATH.exists():
        return 0
    succeeded = written_ids(RAW_PAIRS_PATH)
    latest: dict[str, dict] = {}
    for record in read_jsonl(FAILURES_PATH):
        if record["id"] not in succeeded:
            # Keep only the latest failure of an id (the retry round's).
            latest[record["id"]] = record
    kept = list(latest.values())
    removed = len(read_jsonl(FAILURES_PATH)) - len(kept)
    write_jsonl_atomic(FAILURES_PATH, kept, force=True)
    return removed


def retryable_failures(failures: list[dict], manifest: list[dict]) -> list[str]:
    """Return ids that failed in the first round in a way a retry may fix."""
    already_retried = submitted_ids(manifest, retry=True)
    ids = []
    for failure in failures:
        if failure["id"] in already_retried or failure.get("retry"):
            continue
        if failure["result_type"] not in RETRYABLE_RESULT_TYPES:
            continue
        if failure["error_type"] == INVALID_REQUEST_ERROR:
            continue
        ids.append(failure["id"])
    return ids


def usage_from_record(record: dict) -> GenerationResult:
    return GenerationResult(
        text=record["output"],
        stop_reason=record["stop_reason"],
        input_tokens=record["input_tokens"],
        output_tokens=record["output_tokens"],
        cache_read_input_tokens=record["cache_read_input_tokens"],
        cache_creation_input_tokens=record["cache_creation_input_tokens"],
    )
