"""GPU step 5: compare the systems on dev, test and the gold set.

Runs each system named in --systems on seeded dev and test sources (and on
the gold rows Matthew has filled in), saves every output to
reports/outputs/<system>.jsonl, scores them, and writes the report.
Systems: copy, fallback_only, seq2seq_only, seq2seq_hybrid, llm_only,
llm_hybrid, teacher (see src/hebsimp/systems.py).

Also writes the blind rating sheet reports/human_rating.csv (with its key
in reports/human_rating_key.csv) from the hybrid and fallback systems.

    --rescore            recompute the metrics from the saved outputs; no
                         generator is loaded, so it runs on CPU
    --summarize-ratings  print mean 1-5 scores per system from the filled sheet

Usage:
    uv run python scripts/gpu_5_evaluate.py --systems copy fallback_only \\
        seq2seq_only seq2seq_hybrid teacher --report reports/eval_seq2seq.md
    uv run python scripts/gpu_5_evaluate.py --systems llm_only llm_hybrid \\
        --report reports/eval_llm.md [--llm-4bit]
    uv run python scripts/gpu_5_evaluate.py --rescore
    uv run python scripts/gpu_5_evaluate.py --summarize-ratings
"""

import json
from pathlib import Path

from hebsimp.cli import make_parser, print_mode
from hebsimp.config import (
    EVAL_SEED_OFFSET,
    EVAL_SOURCES_PER_SPLIT,
    HUMAN_RATING_SOURCES,
    RANDOM_SEED,
    REPORTS_DIR,
)
from hebsimp.device import set_seed
from hebsimp.eval_report import (
    RATING_PATH,
    rating_means,
    report_lines,
    write_rating_sheet,
)
from hebsimp.evaluation import (
    OUTPUTS_DIR,
    RATED_SYSTEMS,
    SYSTEM_NAMES,
    evaluation_sources,
    gold_references,
    human_rating_sources,
    load_outputs,
    output_path,
    run_system,
    score_system,
)
from hebsimp.jsonl_io import write_jsonl_atomic, write_lines_atomic
from hebsimp.model_sizes import system_sizes
from hebsimp.systems import system_function, teacher_sources, teacher_system
from hebsimp.validator import validate_many

DEFAULT_REPORT = REPORTS_DIR / "eval.md"


def generate(systems: list[str], llm_4bit: bool, force: bool) -> None:
    """Run each system and save its outputs."""
    sources = evaluation_sources(EVAL_SOURCES_PER_SPLIT, RANDOM_SEED + EVAL_SEED_OFFSET)
    for system in systems:
        if output_path(system).exists() and not force:
            raise SystemExit(
                f"{output_path(system)} exists. Pass --force to regenerate, or "
                "--rescore to score the saved outputs."
            )
        print(f"Running {system} ...")
        if system == "teacher":
            outputs = run_system(system, teacher_sources(sources), teacher_system)
        else:
            outputs = run_system(system, sources, system_function(system, llm_4bit))
        write_jsonl_atomic(output_path(system), outputs, force=True)
        print(f"  saved {len(outputs):,} outputs to {output_path(system)}")


def verdict_record(output, verdict) -> dict:
    return {
        "dataset": output.dataset,
        "id": output.id,
        "passed": verdict.passed,
        "similarity": round(verdict.similarity, 4),
        "reasons": [failure.reason.value for failure in verdict.failures],
    }


def score(systems: list[str]) -> dict[str, dict]:
    """Validate and score each system's saved outputs; save the verdicts too."""
    references = gold_references()
    scores = {}
    for system in systems:
        outputs = load_outputs(system)
        verdicts = validate_many([(o.source, o.output) for o in outputs])
        records = [verdict_record(o, v) for o, v in zip(outputs, verdicts, strict=True)]
        write_jsonl_atomic(
            OUTPUTS_DIR / f"{system}.verdicts.jsonl", records, force=True
        )
        scores[system] = score_system(outputs, verdicts, references)
    return scores


def report_notes() -> list[str]:
    notes = []
    if not gold_references():
        notes.append(
            "No gold references are filled in (data/gold_sources.csv), so SARI "
            "is skipped."
        )
    notes.append(
        "teacher is scored only on the sources that have a valid Claude output, "
        "so it is an upper reference, not a like-for-like comparison."
    )
    return notes


def write_outputs_report(scores: dict, report: Path) -> None:
    lines = report_lines(scores, report_notes(), system_sizes(list(scores)))
    write_lines_atomic(report, ["\n".join(lines) + "\n"], force=True)
    report.with_suffix(".json").write_text(
        json.dumps(scores, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(f"Report: {report} (numbers in {report.with_suffix('.json')})")


def update_rating_sheet(force: bool) -> None:
    """Write the rating sheet from every rated system with saved outputs."""
    outputs = {}
    for system in RATED_SYSTEMS:
        if output_path(system).exists():
            outputs[system] = load_outputs(system)
    if not outputs:
        return
    ids = human_rating_sources(outputs, HUMAN_RATING_SOURCES)
    if write_rating_sheet(outputs, ids, force):
        print(f"Blind rating sheet: {RATING_PATH}")


def saved_systems() -> list[str]:
    return [name for name in SYSTEM_NAMES if output_path(name).exists()]


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument("--systems", nargs="+", choices=SYSTEM_NAMES)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--rescore", action="store_true", help="score saved outputs")
    parser.add_argument("--summarize-ratings", action="store_true")
    parser.add_argument("--llm-4bit", action="store_true", help="LLM in 4 bits")
    parser.add_argument("--force", action="store_true", help="regenerate outputs")
    args = parser.parse_args()
    print_mode()
    set_seed()
    if args.summarize_ratings:
        for system, means in rating_means().items():
            cells = ", ".join(f"{name} {value:.2f}" for name, value in means.items())
            print(f"{system}: {cells}")
        return
    systems = args.systems or (saved_systems() if args.rescore else None)
    if not systems:
        raise SystemExit("Name the systems with --systems (or use --rescore).")
    if not args.rescore:
        generate(systems, args.llm_4bit, args.force)
    write_outputs_report(score(systems), args.report)
    update_rating_sheet(args.force)


if __name__ == "__main__":
    main()
