"""Build reports/SUMMARY.md from everything the evaluation saved in reports/.

It reads only saved files (the eval*.json metrics, reports/outputs/ and the
rating sheet), so it runs anywhere, without a GPU or any model.

Example:
    summary_lines()  ->  ["# Results summary", "", "| system | ...", ...]
"""

import json
import random
from collections import Counter

from hebsimp.config import RANDOM_SEED, REPORTS_DIR, SUMMARY_DISAGREEMENT_EXAMPLES
from hebsimp.eval_report import (
    RATING_KEY_PATH,
    RATING_PATH,
    metrics_table,
    path_lines,
    rating_means,
)
from hebsimp.evaluation import OUTPUTS_DIR, SYSTEM_NAMES, load_outputs, output_path
from hebsimp.jsonl_io import read_jsonl

# Failure reasons listed for the main system, with this many examples each.
TOP_FAILURE_REASONS = 3
EXAMPLES_PER_REASON = 2
MAIN_SYSTEM = "seq2seq_hybrid"


def load_scores() -> dict[str, dict]:
    """Return every system's metrics from the eval*.json files (newest wins)."""
    scores = {}
    for path in sorted(REPORTS_DIR.glob("eval*.json"), key=lambda p: p.stat().st_mtime):
        scores.update(json.loads(path.read_text(encoding="utf-8")))
    ordered = {}
    for name in SYSTEM_NAMES:
        if name in scores:
            ordered[name] = scores[name]
    return ordered


def disagreement_lines(systems: list[str]) -> list[str]:
    """Return test examples where the systems' outputs differ the most."""
    by_id: dict[str, dict[str, str]] = {}
    sources = {}
    for system in systems:
        for output in load_outputs(system):
            if output.dataset == "test":
                by_id.setdefault(output.id, {})[system] = output.output
                sources[output.id] = output.source
    ranked = []
    for source_id, outputs in by_id.items():
        ranked.append((len(set(outputs.values())), source_id))
    random.Random(RANDOM_SEED).shuffle(ranked)
    ranked.sort(key=lambda entry: -entry[0])
    lines = []
    for _distinct, source_id in ranked[:SUMMARY_DISAGREEMENT_EXAMPLES]:
        lines += [f"**{source_id}**: {sources[source_id]}", ""]
        for system, text in by_id[source_id].items():
            lines.append(f"- {system}: {text}")
        lines.append("")
    return lines


def failure_lines(system: str) -> list[str]:
    """Return the system's most common failure reasons, with examples."""
    verdicts_path = OUTPUTS_DIR / f"{system}.verdicts.jsonl"
    if not verdicts_path.exists():
        return [f"No saved verdicts for {system}."]
    outputs = {(o.dataset, o.id): o for o in load_outputs(system)}
    reasons: Counter[str] = Counter()
    examples: dict[str, list] = {}
    for verdict in read_jsonl(verdicts_path):
        for reason in verdict["reasons"]:
            reasons[reason] += 1
            examples.setdefault(reason, []).append(
                outputs[(verdict["dataset"], verdict["id"])]
            )
    lines = []
    for reason, count in reasons.most_common(TOP_FAILURE_REASONS):
        lines += [f"### {reason} ({count})", ""]
        for output in examples[reason][:EXAMPLES_PER_REASON]:
            lines += [f"- source: {output.source}", f"  output: {output.output}"]
        lines.append("")
    return lines or ["No failures."]


def rating_lines() -> list[str]:
    if not (RATING_PATH.exists() and RATING_KEY_PATH.exists()):
        return ["No rating sheet yet."]
    means = rating_means()
    if not means:
        return ["The rating sheet is not filled in yet."]
    lines = []
    for system, columns in means.items():
        cells = ", ".join(f"{name} {value:.2f}" for name, value in columns.items())
        lines.append(f"- {system}: {cells}")
    return lines


def summary_lines() -> list[str]:
    scores = load_scores()
    if not scores:
        raise FileNotFoundError(
            "No reports/eval*.json found. Run scripts/gpu_5_evaluate.py first."
        )
    systems = [name for name in scores if output_path(name).exists()]
    lines = ["# Results summary", ""]
    for group in ("dev", "test", "gold"):
        if any(group in by_group for by_group in scores.values()):
            lines += [f"## {group}", "", *metrics_table(scores, group), ""]
            lines += [*path_lines(scores, group), ""]
    lines += ["## Where the systems disagree (test)", "", *disagreement_lines(systems)]
    lines += ["## Human ratings (1-5)", "", *rating_lines(), ""]
    lines += [f"## Top failure reasons of {MAIN_SYSTEM}", ""]
    if MAIN_SYSTEM in systems:
        lines += failure_lines(MAIN_SYSTEM)
    else:
        lines.append(f"{MAIN_SYSTEM} was not evaluated.")
    return lines
