"""Keep all API spending, pilot and batches together, under SPEND_LIMIT_USD.

Committed spending is what is already billed plus what the batches that
are still running will cost:

    pilot calls (standard prices)
    + fetched batch results (batch prices)
    + unfetched requests x the estimated cost per request

Until a batch result is fetched, a request is priced from the pilot with no
cache hits at all, because batch cache hits are best-effort. After that, it
is priced from the mean actual cost of the fetched results.

Example:
    committed_spend("claude-sonnet-5-5", "plain")  ->  31.40
    affordable_count(...)                           ->  12_345
"""

import math

from hebsimp.batch_runner import (
    FAILURES_PATH,
    RAW_PAIRS_PATH,
    load_manifest,
    usage_from_record,
)
from hebsimp.claude_client import cost_usd
from hebsimp.config import MAX_PILOT_ROUNDS, PILOT_ROUND, SPEND_LIMIT_USD
from hebsimp.jsonl_io import read_jsonl
from hebsimp.pilot import load_raw, pilot_raw_path, uncached


def pilot_spend() -> float:
    """Return what the calls of every pilot round cost (USD, standard prices)."""
    total = 0.0
    for round_number in range(1, MAX_PILOT_ROUNDS + 1):
        for job, result in load_raw(pilot_raw_path(round_number)).items():
            total += cost_usd(result, job.model, batch=False)
    return total


def fetched_pairs() -> list[dict]:
    return read_jsonl(RAW_PAIRS_PATH) if RAW_PAIRS_PATH.exists() else []


def batch_spend() -> float:
    """Return what the fetched batch results cost (US dollars)."""
    total = 0.0
    for record in fetched_pairs():
        total += cost_usd(usage_from_record(record), record["model"], batch=True)
    return total


def unfetched_count() -> int:
    """Return how many submitted requests have no result stored yet.

    A request is settled once it has a pair, or a failure from the last
    batch it was sent in.
    """
    last_batch = {}
    for entry in load_manifest():
        for source_id in entry["source_ids"]:
            last_batch[source_id] = entry["batch_id"]
    settled = {record["id"] for record in fetched_pairs()}
    if FAILURES_PATH.exists():
        for failure in read_jsonl(FAILURES_PATH):
            if last_batch.get(failure["id"]) == failure["batch_id"]:
                settled.add(failure["id"])
    return len(set(last_batch) - settled)


def cost_per_request(model: str, variant: str) -> float:
    """Return the estimated batch cost of one more request (US dollars)."""
    fetched = [record for record in fetched_pairs() if record["model"] == model]
    if fetched:
        costs = [cost_usd(usage_from_record(r), model, batch=True) for r in fetched]
        return sum(costs) / len(costs)
    costs = []
    for job, result in load_raw(pilot_raw_path(PILOT_ROUND)).items():
        if job.model == model and job.variant == variant:
            costs.append(cost_usd(uncached(result), model, batch=True))
    if not costs:
        raise SystemExit(f"No pilot results for {model} / {variant}.")
    return sum(costs) / len(costs)


def billed_spend() -> float:
    """Return what the pilot and the fetched batch results cost (USD)."""
    return pilot_spend() + batch_spend()


def committed_spend(model: str, variant: str) -> float:
    """Return billed spending plus the estimate for unfetched requests (USD)."""
    outstanding = unfetched_count() * cost_per_request(model, variant)
    return pilot_spend() + batch_spend() + outstanding


def affordable_count(model: str, variant: str) -> int:
    """Return how many more requests fit under SPEND_LIMIT_USD."""
    room = SPEND_LIMIT_USD - committed_spend(model, variant)
    return max(0, math.floor(room / cost_per_request(model, variant)))
