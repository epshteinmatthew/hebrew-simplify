"""Step 4: simplify every source with the Message Batches API.

Subcommands, in the order they are used:
    freeze-prompt        save the rendered system prompt and its SHA-256
    estimate             print the request count and projected cost
    check                send ONE source through the normal Messages API
    submit --max-cost-usd N [--limit K] [--yes]
                         send not-yet-submitted sources in batches; before
                         any batch result is fetched, only a seeded random
                         FIRST_BATCH_FRACTION of them
    status               print each batch's status (run it again to refresh)
    fetch                download the results of every ended batch
    retry --max-cost-usd N [--yes]
                         one new batch for expired or server-errored requests
    cost                 print the actual cost of the stored results

Usage:
    uv run scripts/04_generate.py <subcommand> [options]
"""

import argparse
import math

from hebsimp.batch_runner import (
    FAILURES_PATH,
    FROZEN_PROMPT_PATH,
    MANIFEST_PATH,
    RAW_PAIRS_PATH,
    build_request,
    chunk,
    drop_recovered_failures,
    fewshot_source_ids,
    freeze_prompt,
    load_frozen_prompt,
    load_manifest,
    read_frozen_prompt,
    retryable_failures,
    store_results,
    submit_chunk,
    submitted_ids,
    usage_from_record,
)
from hebsimp.budget import (
    affordable_count,
    committed_spend,
    cost_per_request,
    fetched_pairs,
)
from hebsimp.claude_client import cost_usd, make_client, record_spend, simplify_once
from hebsimp.cli import add_rehearsal_option, make_parser, print_mode, write_report
from hebsimp.config import (
    BATCH_CHUNK_SIZE,
    BATCH_PRICE_FACTOR,
    BATCH_SEED_OFFSET,
    FIRST_BATCH_FRACTION,
    PROMPT_VARIANTS,
    RANDOM_SEED,
    SPEND_LIMIT_USD,
)
from hebsimp.jsonl_io import read_jsonl
from hebsimp.prompt import build_user_message
from hebsimp.records import SourceSentence
from hebsimp.sources import SOURCES_PATH
from hebsimp.whitelist import pick_random


def chosen_model_and_variant() -> tuple[str, str]:
    """Return the model and variant saved by freeze-prompt."""
    frozen = read_frozen_prompt()
    return frozen.model, frozen.variant


def load_sources() -> dict[str, SourceSentence]:
    records = [SourceSentence(**data) for data in read_jsonl(SOURCES_PATH)]
    return {record.id: record for record in records}


def print_estimate(count: int) -> float:
    model, variant = chosen_model_and_variant()
    estimate = cost_per_request(model, variant) * count
    committed = committed_spend(model, variant)
    print(f"{count:,} requests to {model} ({variant}); projected cost ${estimate:,.2f}")
    print(
        f"Committed so far ${committed:,.2f}; room for "
        f"{affordable_count(model, variant):,} more under ${SPEND_LIMIT_USD:,.0f}"
    )
    if committed + estimate > SPEND_LIMIT_USD:
        raise SystemExit(
            f"${committed:,.2f} + ${estimate:,.2f} exceeds SPEND_LIMIT_USD; "
            "pass a smaller --limit."
        )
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
    frozen = freeze_prompt(args.model, args.variant, args.force)
    print(f"Froze the prompt for {frozen.model} / {frozen.variant}")
    print(f"SHA-256: {frozen.sha256}, saved to {FROZEN_PROMPT_PATH}")


def command_estimate(args) -> None:
    pending = set(load_sources()) - submitted_ids(load_manifest())
    print_estimate(len(pending))


def command_check(args) -> None:
    model, variant = chosen_model_and_variant()
    system_prompt = load_frozen_prompt().system_prompt
    sources = load_sources()
    source = sources[min(sources)]
    message = build_user_message(source, variant)
    result = simplify_once(make_client(), model, system_prompt, message)
    record_spend("04_check", model, cost_usd(result, model, batch=False), 1)
    print(f"Source: {source.text}\nOutput: {result.text}\n{result}")


def submit_ids(ids: list[str], args, retry: bool) -> None:
    """Estimate, confirm, then submit ids in chunks of BATCH_CHUNK_SIZE."""
    model, variant = chosen_model_and_variant()
    frozen = load_frozen_prompt()
    system_prompt, digest = frozen.system_prompt, frozen.sha256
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


def submit_count(pending: int, limit: int | None) -> int:
    """Return how many pending sources to submit now."""
    count = pending if limit is None else min(pending, limit)
    if not fetched_pairs():
        # Nothing measured yet: send a first slice, priced with no cache.
        count = min(count, math.ceil(pending * FIRST_BATCH_FRACTION))
    return count


def command_submit(args) -> None:
    pending = sorted(set(load_sources()) - submitted_ids(load_manifest()))
    if not pending:
        print(f"Every source is already in {MANIFEST_PATH}.")
        return
    excluded = fewshot_source_ids(load_sources())
    if excluded:
        print(f"Leaving out {len(excluded)} sources used as few-shot examples.")
        pending = [source_id for source_id in pending if source_id not in excluded]
    count = submit_count(len(pending), args.limit)
    ids = pick_random(pending, count, RANDOM_SEED + BATCH_SEED_OFFSET)
    print(f"{len(pending):,} sources not yet submitted; submitting {count:,}.")
    submit_ids(ids, args, retry=False)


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
    records = read_jsonl(RAW_PAIRS_PATH)
    for record in records:
        usage = usage_from_record(record)
        total += cost_usd(usage, record["model"], batch=True)
        input_tokens += (
            usage.input_tokens
            + usage.cache_read_input_tokens
            + usage.cache_creation_input_tokens
        )
        cache_read += usage.cache_read_input_tokens
    model, variant = chosen_model_and_variant()
    failures = read_jsonl(FAILURES_PATH) if FAILURES_PATH.exists() else []
    lines = [
        "# Generation",
        "",
        f"- Model and variant: {model} / {variant}",
        f"- Batches: {len(load_manifest())}",
        f"- Pairs fetched: {len(records):,}; failures still unresolved: "
        f"{len(failures):,}",
        f"- Actual cost at batch prices (factor {BATCH_PRICE_FACTOR}): ${total:,.2f}",
        f"- Cache-read share of input tokens: {cache_read / max(input_tokens, 1):.1%}",
        f"- Committed spending, pilot included: "
        f"${committed_spend(model, variant):,.2f} of ${SPEND_LIMIT_USD:,.0f}",
    ]
    print("\n".join(lines))
    write_report("generation.md", lines)


def add_spend_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--max-cost-usd", type=float, required=True)
    parser.add_argument("--yes", action="store_true", help="skip typing yes")


def main() -> None:
    parser = make_parser(__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze-prompt")
    freeze.add_argument(
        "--model", required=True, help="API model id, e.g. claude-sonnet-5-5"
    )
    freeze.add_argument(
        "--variant", required=True, choices=PROMPT_VARIANTS, help="user-message variant"
    )
    freeze.add_argument("--force", action="store_true", help="overwrite the record")
    for name in ("estimate", "check", "status", "fetch", "cost"):
        commands.add_parser(name)
    submit = commands.add_parser("submit")
    add_spend_options(submit)
    submit.add_argument("--limit", type=int, help="submit at most this many")
    add_spend_options(commands.add_parser("retry"))
    for subparser in commands.choices.values():
        add_rehearsal_option(subparser)
    args = parser.parse_args()
    print_mode()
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
