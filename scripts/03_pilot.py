"""Step 3: pilot each (model, prompt variant) on 100 sources and compare.

Prints a cost estimate and asks for "yes" before calling the API (or pass
--yes). Every result is saved to data/pilot_raw.jsonl as it arrives, so a
rerun only makes the missing calls. Then validates every output, writes
data/pilot_review.csv and prints one summary line per combination.

Usage:
    uv run scripts/03_pilot.py [--yes] [--force]
"""

import argparse

from hebsimp.budget import pilot_spend
from hebsimp.claude_client import make_client, simplify_once
from hebsimp.config import (
    ESTIMATE_OUTPUT_TOKENS,
    MODEL_PRICES_PER_MTOK,
    PILOT_MODELS,
    PILOT_SAMPLE_SIZE,
    PILOT_SEED_OFFSET,
    PILOT_THREADS,
    PROMPT_VARIANTS,
    RANDOM_SEED,
    SPEND_LIMIT_USD,
)
from hebsimp.csv_io import write_csv_atomic
from hebsimp.jsonl_io import read_jsonl
from hebsimp.pilot import (
    PILOT_RAW_PATH,
    PILOT_REVIEW_PATH,
    ComboSummary,
    Job,
    choose_combo,
    evaluate,
    load_raw,
    make_jobs,
    review_header,
    review_rows,
    run_jobs,
    sample_pilot_sources,
    summarize,
)
from hebsimp.prompt import build_system_prompt, build_user_message
from hebsimp.records import SourceSentence
from hebsimp.runtime import set_seed
from hebsimp.sources import SOURCES_PATH

TOKENS_PER_MILLION = 1_000_000


def estimate_cost(client, system_prompt: str, jobs: list[Job]) -> float:
    """Return an upper-bound cost in US dollars: no cache hits, standard prices."""
    total = 0.0
    for model in PILOT_MODELS:
        counted = client.messages.count_tokens(
            model=model,
            system=system_prompt,
            messages=[{"role": "user", "content": "<sentence>x</sentence>"}],
        )
        calls = sum(1 for job in jobs if job.model == model)
        input_price, output_price, _read, _write = MODEL_PRICES_PER_MTOK[model]
        per_call = (
            counted.input_tokens * input_price + ESTIMATE_OUTPUT_TOKENS * output_price
        ) / TOKENS_PER_MILLION
        print(f"  {model}: {counted.input_tokens:,} prompt tokens, {calls} calls")
        total += per_call * calls
    return total


def confirm(estimate: float, assume_yes: bool) -> None:
    print(f"Estimated pilot cost: at most ${estimate:.2f}")
    if estimate > SPEND_LIMIT_USD / 10:
        raise SystemExit("The pilot would use over a tenth of the budget.")
    if assume_yes:
        return
    if input('Type "yes" to call the API: ').strip() != "yes":
        raise SystemExit("Not confirmed; nothing was sent.")


def print_summary(summary: ComboSummary) -> None:
    reasons = ", ".join(f"{r} {n}" for r, n in summary.reasons.most_common())
    print(f"\n{summary.model} / {summary.variant}  ({summary.calls} calls)")
    print(f"  pass rate          {summary.pass_rate:.1%}")
    print(f"  failure reasons    {reasons or '-'}")
    print(f"  mean similarity    {summary.mean_similarity:.3f}")
    print(f"  mean length ratio  {summary.mean_length_ratio:.2f} (output/source words)")
    print(
        f"  mean tokens        {summary.mean_input_tokens:,.0f} in, "
        f"{summary.mean_output_tokens:,.0f} out"
    )
    print(
        f"  30,000 at batch    ${summary.projected_cost_usd:,.0f} "
        f"(${summary.projected_cost_no_cache_usd:,.0f} with no cache hits)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--yes", action="store_true", help="skip the confirmation")
    parser.add_argument("--force", action="store_true", help="overwrite the CSV")
    args = parser.parse_args()
    set_seed()

    records = [SourceSentence(**data) for data in read_jsonl(SOURCES_PATH)]
    sample = sample_pilot_sources(
        records, PILOT_SAMPLE_SIZE, RANDOM_SEED + PILOT_SEED_OFFSET
    )
    sources_by_id = {source.id: source for source in sample}
    jobs = make_jobs(sample, PILOT_MODELS, PROMPT_VARIANTS)
    system_prompt = build_system_prompt()
    client = make_client()

    if len(load_raw(PILOT_RAW_PATH)) < len(jobs):
        confirm(estimate_cost(client, system_prompt, jobs), args.yes)

    def generate(model: str, variant: str, source: SourceSentence):
        message = build_user_message(source, variant)
        return simplify_once(client, model, system_prompt, message)

    errors = run_jobs(jobs, sources_by_id, generate, PILOT_RAW_PATH, PILOT_THREADS)
    if errors:
        print("\n".join(errors[:10]))
        raise SystemExit(f"{len(errors)} calls failed. Rerun to retry only those.")

    outcomes = evaluate(jobs, load_raw(PILOT_RAW_PATH), sources_by_id)
    combos = [(model, variant) for model in PILOT_MODELS for variant in PROMPT_VARIANTS]
    rows = review_rows(outcomes, sample, combos)
    if PILOT_REVIEW_PATH.exists() and not args.force:
        print(f"{PILOT_REVIEW_PATH} exists; pass --force to rewrite it.")
    else:
        write_csv_atomic(PILOT_REVIEW_PATH, review_header(combos), rows, args.force)

    summaries = summarize(outcomes, sources_by_id, full_run_size=len(records))
    for summary in summaries:
        print_summary(summary)
    spent = pilot_spend()
    print(f"\nPilot cost: ${spent:.2f}")
    best = choose_combo(summaries, budget_usd=SPEND_LIMIT_USD - spent)
    print(f"Best: {best.model} / {best.variant}")


if __name__ == "__main__":
    main()
