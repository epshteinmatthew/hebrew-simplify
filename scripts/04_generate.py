"""Step 4: simplify every source with the Message Batches API.

Subcommands, in the order they are used:
    freeze-prompt        save the rendered system prompt and its SHA-256
    estimate             print the request count and projected cost
    check                send ONE source through the normal Messages API
    submit --max-cost-usd N [--yes]
                         send every not-yet-submitted source in batches
    status               print each batch's status (run it again to refresh)
    fetch                download the results of every ended batch
    retry --max-cost-usd N [--yes]
                         one new batch for expired or server-errored requests
    cost                 print the actual cost of the stored results

Usage:
    uv run scripts/04_generate.py <subcommand> [options]
"""

import argparse

from hebsimp.batch_runner import (
    FAILURES_PATH,
    MANIFEST_PATH,
    RAW_PAIRS_PATH,
    build_request,
    chunk,
    drop_recovered_failures,
    freeze_prompt,
    load_frozen_prompt,
    load_manifest,
    retryable_failures,
    store_results,
    submit_chunk,
    submitted_ids,
    usage_from_record,
)
from hebsimp.claude_client import cost_usd, make_client, simplify_once
from hebsimp.config import (
    BATCH_CHUNK_SIZE,
    BATCH_PRICE_FACTOR,
    GENERATION_MODEL,
    GENERATION_VARIANT,
)
from hebsimp.jsonl_io import read_jsonl
from hebsimp.pilot import PILOT_RAW_PATH, load_raw
from hebsimp.prompt import build_user_message
from hebsimp.records import SourceSentence
from hebsimp.sources import SOURCES_PATH


def chosen_model_and_variant() -> tuple[str, str]:
    if GENERATION_MODEL is None or GENERATION_VARIANT is None:
        raise SystemExit(
            "Set GENERATION_MODEL and GENERATION_VARIANT in config.py from the "
            "Step 3 pilot first."
        )
    return GENERATION_MODEL, GENERATION_VARIANT


def load_sources() -> dict[str, SourceSentence]:
    records = [SourceSentence(**data) for data in read_jsonl(SOURCES_PATH)]
    return {record.id: record for record in records}


def mean_pilot_cost(model: str, variant: str) -> float:
    """Return the mean batch cost per request measured in the pilot (USD)."""
    costs = []
    for job, result in load_raw(PILOT_RAW_PATH).items():
        if job.model == model and job.variant == variant:
            costs.append(cost_usd(result, model, batch=True))
    if not costs:
        raise SystemExit(
            f"No pilot results for {model} / {variant} in {PILOT_RAW_PATH}."
        )
    return sum(costs) / len(costs)


def print_estimate(count: int) -> float:
    model, variant = chosen_model_and_variant()
    estimate = mean_pilot_cost(model, variant) * count
    print(f"{count:,} requests to {model} ({variant}); projected cost ${estimate:,.2f}")
    return estimate


def confirm_spend(estimate: float, max_cost: float, assume_yes: bool) -> None:
    if estimate > max_cost:
        raise SystemExit(
            f"Estimate ${estimate:,.2f} exceeds --max-cost-usd {max_cost}."
        )
    if assume_yes:
        return
    if input('Type "yes" to submit: ').strip() != "yes":
        raise SystemExit("Not confirmed; nothing was submitted.")


def command_freeze_prompt(args) -> None:
    digest = freeze_prompt(args.force)
    print(f"Frozen prompt SHA-256: {digest}")


def command_estimate(args) -> None:
    pending = set(load_sources()) - submitted_ids(load_manifest())
    print_estimate(len(pending))


def command_check(args) -> None:
    model, variant = chosen_model_and_variant()
    system_prompt, _digest = load_frozen_prompt()
    sources = load_sources()
    source = sources[min(sources)]
    message = build_user_message(source, variant)
    result = simplify_once(make_client(), model, system_prompt, message)
    print(f"Source: {source.text}\nOutput: {result.text}\n{result}")


def submit_ids(ids: list[str], args, retry: bool) -> None:
    """Estimate, confirm, then submit ids in chunks of BATCH_CHUNK_SIZE."""
    model, variant = chosen_model_and_variant()
    system_prompt, digest = load_frozen_prompt()
    sources = load_sources()
    confirm_spend(print_estimate(len(ids)), args.max_cost_usd, args.yes)
    client = make_client()
    manifest = load_manifest()
    for ids_chunk in chunk(sorted(ids), BATCH_CHUNK_SIZE):
        requests = []
        for source_id in ids_chunk:
            requests.append(
                build_request(sources[source_id], model, system_prompt, variant)
            )
        batch_id = submit_chunk(
            client, requests, manifest, model=model, digest=digest, retry=retry
        )
        print(f"Submitted {batch_id} with {len(requests):,} requests")


def command_submit(args) -> None:
    pending = set(load_sources()) - submitted_ids(load_manifest())
    if not pending:
        print(f"Every source is already in {MANIFEST_PATH}.")
        return
    submit_ids(list(pending), args, retry=False)


def command_status(args) -> None:
    client = make_client()
    for entry in load_manifest():
        batch = client.messages.batches.retrieve(entry["batch_id"])
        counts = batch.request_counts
        print(
            f"{entry['batch_id']}  {batch.processing_status:<11} "
            f"processing {counts.processing}, succeeded {counts.succeeded}, "
            f"errored {counts.errored}, canceled {counts.canceled}, "
            f"expired {counts.expired}"
        )


def command_fetch(args) -> None:
    client = make_client()
    sources = load_sources()
    for entry in load_manifest():
        batch = client.messages.batches.retrieve(entry["batch_id"])
        if batch.processing_status != "ended":
            print(f"{entry['batch_id']} is {batch.processing_status}; skipped.")
            continue
        results = client.messages.batches.results(entry["batch_id"])
        pairs, failures = store_results(results, sources, entry)
        print(f"{entry['batch_id']}: {pairs:,} new pairs, {failures:,} new failures")
    removed = drop_recovered_failures()
    print(f"Removed {removed} failures that later succeeded. See {RAW_PAIRS_PATH}.")


def command_retry(args) -> None:
    if not FAILURES_PATH.exists():
        print("No failures to retry.")
        return
    failures = read_jsonl(FAILURES_PATH)
    for failure in failures:
        if failure["error_type"] == "invalid_request_error":
            print(f"Invalid request, not retried: {failure}")
    ids = retryable_failures(failures, load_manifest())
    if not ids:
        print("Nothing retryable.")
        return
    submit_ids(ids, args, retry=True)


def command_cost(args) -> None:
    total = 0.0
    input_tokens = 0
    cache_read = 0
    for record in read_jsonl(RAW_PAIRS_PATH):
        usage = usage_from_record(record)
        total += cost_usd(usage, record["model"], batch=True)
        input_tokens += (
            usage.input_tokens
            + usage.cache_read_input_tokens
            + usage.cache_creation_input_tokens
        )
        cache_read += usage.cache_read_input_tokens
    print(f"Actual cost (batch prices, factor {BATCH_PRICE_FACTOR}): ${total:,.2f}")
    print(f"Cache-read share of input tokens: {cache_read / max(input_tokens, 1):.1%}")


def add_spend_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--max-cost-usd", type=float, required=True)
    parser.add_argument("--yes", action="store_true", help="skip typing yes")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze-prompt")
    freeze.add_argument("--force", action="store_true")
    for name in ("estimate", "check", "status", "fetch", "cost"):
        commands.add_parser(name)
    add_spend_options(commands.add_parser("submit"))
    add_spend_options(commands.add_parser("retry"))
    args = parser.parse_args()
    handlers = {
        "freeze-prompt": command_freeze_prompt,
        "estimate": command_estimate,
        "check": command_check,
        "submit": command_submit,
        "status": command_status,
        "fetch": command_fetch,
        "retry": command_retry,
        "cost": command_cost,
    }
    handlers[args.command](args)


if __name__ == "__main__":
    main()
