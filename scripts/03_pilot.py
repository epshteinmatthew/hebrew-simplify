"""Step 3: pilot each (model, prompt variant) on 100 sources and compare.

Prints a cost estimate and asks for "yes" before calling the API (or pass
--yes). Every result is saved to data/pilot_raw.jsonl as it arrives, so a
rerun only makes the missing calls. Then validates every output and writes
reports/pilot_review_round<N>.csv (every output) and reports/pilot.md (one
summary per combination).

Round 2 runs the revised prompt on the same sources; each round has its
own files (data/pilot_raw_round<N>.jsonl, data/pilot_review_round<N>.csv).

Usage:
    uv run scripts/03_pilot.py [--round N] [--yes] [--force]
"""

import threading

from hebsimp.budget import billed_spend, pilot_spend
from hebsimp.claude_client import cost_usd, make_client, record_spend, simplify_once
from hebsimp.cli import make_parser, print_mode, write_report
from hebsimp.config import (
    ESTIMATE_OUTPUT_TOKENS,
    MAX_PILOT_ROUNDS,
    MIN_PILOT_PASS_RATE,
    MODEL_PRICES_PER_MTOK,
    PILOT_MODELS,
    PILOT_ROUND,
    PILOT_SAMPLE_SIZE,
    PILOT_SEED_OFFSET,
    PILOT_THREADS,
    PROMPT_VARIANTS,
    RANDOM_SEED,
    SPEND_LIMIT_USD,
)
from hebsimp.csv_io import write_csv_atomic
from hebsimp.device import set_seed
from hebsimp.jsonl_io import read_jsonl
from hebsimp.pilot import (
    ComboSummary,
    Job,
    choose_combo,
    evaluate,
    load_raw,
    make_jobs,
    pilot_raw_path,
    pilot_review_path,
    review_header,
    review_rows,
    run_jobs,
    sample_pilot_sources,
    summarize,
)
from hebsimp.prompt import build_system_prompt, build_user_message
from hebsimp.records import SourceSentence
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
    spent = billed_spend()
    if spent + estimate > SPEND_LIMIT_USD:
        raise SystemExit(
            f"${spent:.2f} already spent + ${estimate:.2f} exceeds SPEND_LIMIT_USD."
        )
    if assume_yes:
        return
    if input('Type "yes" to call the API: ').strip() != "yes":
        raise SystemExit("Not confirmed; nothing was sent.")


def summary_lines(summary: ComboSummary, full_run_size: int) -> list[str]:
    reasons = ", ".join(f"{r} {n}" for r, n in summary.reasons.most_common())
    return [
        f"## {summary.model} / {summary.variant} ({summary.calls} calls)",
        "",
        f"- Pass rate: {summary.pass_rate:.1%}",
        f"- Failure reasons: {reasons or '-'}",
        f"- Mean similarity: {summary.mean_similarity:.3f}",
        f"- Mean length ratio: {summary.mean_length_ratio:.2f} (output/source words)",
        f"- Mean tokens: {summary.mean_input_tokens:,.0f} in, "
        f"{summary.mean_output_tokens:,.0f} out",
        f"- {full_run_size:,} sources at batch prices: "
        f"${summary.projected_cost_usd:,.0f} "
        f"(${summary.projected_cost_no_cache_usd:,.0f} with no cache hits)",
        "",
    ]


def report_lines(
    summaries: list[ComboSummary], round_number: int, full_run_size: int
) -> list[str]:
    best = choose_combo(summaries)
    lines = [f"# Pilot, round {round_number}", ""]
    for summary in summaries:
        lines += summary_lines(summary, full_run_size)
    lines += [
        f"Pilot cost so far (all rounds): ${pilot_spend():.2f}",
        "",
        f"Best by the plan's rule: {best.model} / {best.variant} "
        f"({best.pass_rate:.1%}).",
    ]
    if best.pass_rate < MIN_PILOT_PASS_RATE:
        lines.append(
            f"Below {MIN_PILOT_PASS_RATE:.0%}: after the last round, stop paid work."
        )
    lines.append(f"Every output: {pilot_review_path(round_number)}")
    return lines


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument("--yes", action="store_true", help="skip the confirmation")
    parser.add_argument("--force", action="store_true", help="overwrite the CSV")
    parser.add_argument(
        "--round",
        type=int,
        default=PILOT_ROUND,
        choices=range(1, MAX_PILOT_ROUNDS + 1),
        help=f"pilot round to run or re-score (default {PILOT_ROUND})",
    )
    args = parser.parse_args()
    print_mode()
    raw_path = pilot_raw_path(args.round)
    review_path = pilot_review_path(args.round)
    set_seed()

    records = [SourceSentence(**data) for data in read_jsonl(SOURCES_PATH)]
    sample = sample_pilot_sources(
        records, PILOT_SAMPLE_SIZE, RANDOM_SEED + PILOT_SEED_OFFSET
    )
    sources_by_id = {source.id: source for source in sample}
    jobs = make_jobs(sample, PILOT_MODELS, PROMPT_VARIANTS)
    system_prompt = build_system_prompt()
    client = make_client()

    if len(load_raw(raw_path)) < len(jobs):
        confirm(estimate_cost(client, system_prompt, jobs), args.yes)

    ledger_lock = threading.Lock()

    def generate(model: str, variant: str, source: SourceSentence):
        message = build_user_message(source, variant)
        result = simplify_once(client, model, system_prompt, message)
        with ledger_lock:
            record_spend("03_pilot", model, cost_usd(result, model, batch=False), 1)
        return result

    errors = run_jobs(jobs, sources_by_id, generate, raw_path, PILOT_THREADS)
    if errors:
        print("\n".join(errors[:10]))
        raise SystemExit(f"{len(errors)} calls failed. Rerun to retry only those.")

    outcomes = evaluate(jobs, load_raw(raw_path), sources_by_id)
    combos = [(model, variant) for model in PILOT_MODELS for variant in PROMPT_VARIANTS]
    rows = review_rows(outcomes, sample, combos)
    if review_path.exists() and not args.force:
        print(f"{review_path} exists; pass --force to rewrite it.")
    else:
        write_csv_atomic(review_path, review_header(combos), rows, args.force)

    summaries = summarize(outcomes, sources_by_id, full_run_size=len(records))
    lines = report_lines(summaries, args.round, len(records))
    print("\n".join(lines))
    write_report("pilot.md", lines)


if __name__ == "__main__":
    main()
