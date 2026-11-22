"""GPU step 3: choose the checkpoint that passes the validator most often.

Lowest loss is not the goal; passing the validator is. For every saved
checkpoint of a run, generates the top beam for CHECKPOINT_EVAL_SIZE seeded
dev sources and scores validator pass rate, mean similarity and share
unchanged. The highest pass rate wins, ties broken by similarity. The
winner is copied to models/best/ (without optimizer state), with
models/best/CHOSEN.md giving the full table and the reason.

Usage:
    uv run python scripts/gpu_3_pick_checkpoint.py --run-name main [--force]
"""

import shutil
from dataclasses import dataclass
from pathlib import Path

from hebsimp.cli import make_parser, print_mode, write_report
from hebsimp.config import (
    CHECKPOINT_EVAL_SIZE,
    EVAL_SEED_OFFSET,
    MODELS_DIR,
    RANDOM_SEED,
)
from hebsimp.device import set_seed
from hebsimp.evaluation import load_sources, mean, sample_split
from hebsimp.hebrew_text import normalize_for_dedup
from hebsimp.jsonl_io import write_lines_atomic
from hebsimp.seq2seq_generator import Seq2SeqGenerator
from hebsimp.validator import validate_many

BEST_DIR = MODELS_DIR / "best"
# Trainer files that only matter for resuming training.
SKIPPED_FILES = (
    "optimizer.pt",
    "scheduler.pt",
    "rng_state*.pth",
    "*.safetensors.index.json.tmp",
)


@dataclass(frozen=True)
class CheckpointScore:
    path: Path
    pass_rate: float
    mean_similarity: float
    share_unchanged: float


def checkpoint_step(path: Path) -> int:
    return int(path.name.split("-")[-1])


def score_checkpoint(path: Path, sources: list[str]) -> CheckpointScore:
    """Return the top-beam scores of one checkpoint on the given sources."""
    generator = Seq2SeqGenerator.load(path)
    generator = Seq2SeqGenerator(
        generator.model, generator.tokenizer, generator.device, num_candidates=1
    )
    outputs = []
    for source, candidates in zip(
        sources, generator.generate_many(sources), strict=True
    ):
        outputs.append(candidates[0] if candidates else source)
    verdicts = validate_many(list(zip(sources, outputs, strict=True)))
    unchanged = []
    for source, output in zip(sources, outputs, strict=True):
        unchanged.append(
            1.0 if normalize_for_dedup(source) == normalize_for_dedup(output) else 0.0
        )
    return CheckpointScore(
        path,
        mean([1.0 if verdict.passed else 0.0 for verdict in verdicts]),
        mean([verdict.similarity for verdict in verdicts]),
        mean(unchanged),
    )


def table_lines(scores: list[CheckpointScore], chosen: CheckpointScore) -> list[str]:
    lines = [
        "| checkpoint | pass rate | mean similarity | unchanged | chosen |",
        "|---|---|---|---|---|",
    ]
    for score in scores:
        mark = "yes" if score is chosen else ""
        lines.append(
            f"| {score.path.name} | {score.pass_rate:.1%} | "
            f"{score.mean_similarity:.3f} | {score.share_unchanged:.1%} | {mark} |"
        )
    return lines


def copy_to_best(source: Path, force: bool) -> None:
    if BEST_DIR.exists():
        if not force:
            raise SystemExit(f"{BEST_DIR} exists. Pass --force to replace it.")
        shutil.rmtree(BEST_DIR)
    shutil.copytree(source, BEST_DIR, ignore=shutil.ignore_patterns(*SKIPPED_FILES))


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument("--run-name", default="main", help="folder name under models/")
    parser.add_argument("--force", action="store_true", help="replace models/best/")
    args = parser.parse_args()
    print_mode()
    set_seed()

    run_dir = MODELS_DIR / args.run_name
    checkpoints = sorted(run_dir.glob("checkpoint-*"), key=checkpoint_step)
    if not checkpoints:
        raise SystemExit(
            f"No checkpoints in {run_dir}. Run scripts/gpu_2_train.py first."
        )
    sample = sample_split(
        load_sources(), "dev", CHECKPOINT_EVAL_SIZE, RANDOM_SEED + EVAL_SEED_OFFSET
    )
    sources = [record.text for record in sample]
    print(f"Scoring {len(checkpoints)} checkpoints on {len(sources)} dev sources.")
    scores = []
    for path in checkpoints:
        score = score_checkpoint(path, sources)
        print(
            f"  {path.name}: pass {score.pass_rate:.1%}, "
            f"similarity {score.mean_similarity:.3f}"
        )
        scores.append(score)
    chosen = max(scores, key=lambda score: (score.pass_rate, score.mean_similarity))

    copy_to_best(chosen.path, args.force)
    reason = (
        f"{chosen.path.name} has the highest validator pass rate "
        f"({chosen.pass_rate:.1%}) on {len(sources)} dev sources; ties are broken "
        "by mean similarity."
    )
    lines = [
        f"# Chosen checkpoint: {chosen.path.name}",
        "",
        f"Run: {run_dir}",
        "",
        reason,
        "",
    ]
    lines += table_lines(scores, chosen)
    write_lines_atomic(BEST_DIR / "CHOSEN.md", ["\n".join(lines) + "\n"], force=True)
    write_report("checkpoint_choice.md", lines)
    print(f"Copied {chosen.path} to {BEST_DIR}")


if __name__ == "__main__":
    main()
