"""Run the whole pipeline in rehearsal mode, stopping at the first failure.

Every script runs with --rehearsal semantics (HEBSIMP_REHEARSAL=1): tiny
inputs, the fake Claude client and fake local LLM, mT5-small, and every
file under rehearsal/. The order is the real one:

    00_measure_speed -> 01_build_whitelist -> 02_collect_sources -> 03_pilot
    -> 04_generate (freeze-prompt, estimate, check, submit, status, fetch,
       submit the rest, fetch, retry, fetch, cost) -> 05_filter_pairs
    -> pack_for_gpu -> gpu_1_check -> gpu_2_train --sanity -> gpu_2_train
    -> gpu_3_pick_checkpoint -> gpu_4_eval_fallback -> gpu_5_evaluate
    -> pack_results -> summarize_results -> simplify (each generator)

Then, unless --only data or --no-fresh-clone, it repeats the GPU-stage
commands from a fresh clone in a temp folder (uv sync, unpack the
rehearsal bundle), as the GPU machine would.

submit runs twice because the first submit sends only a first slice of the
sources (FIRST_BATCH_FRACTION) until a result has been fetched.

Usage:
    uv run python scripts/rehearse.py                 # everything
    uv run python scripts/rehearse.py --only data     # up to 05_filter_pairs
    uv run python scripts/rehearse.py --only fresh-clone   # reuse the last bundle
"""

import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from hebsimp.cli import make_parser
from hebsimp.config import PROMPTS_DIR, REHEARSAL_ENV_VAR, REHEARSAL_ROOT, REPO_ROOT

# This script itself runs in full mode (it only starts the others in
# rehearsal mode), so rehearsal paths are spelled out here; using config's
# FEWSHOT_PATH would overwrite the real prompts/fewshot.jsonl.
REHEARSAL_FEWSHOT_PATH = REHEARSAL_ROOT / "prompts" / "fewshot.jsonl"
REHEARSAL_BUNDLE_PATH = REHEARSAL_ROOT / "gpu_bundle.tar.gz"

# The rehearsal starts from an empty rehearsal/ folder, except for this
# cache of analyzed sentences, which only saves time.
KEPT_FILES = ("data/analyzer_cache.jsonl",)
PLACEHOLDER_FEWSHOT_PAIRS = 3

DATA_STEPS = [
    ["scripts/00_measure_speed.py"],
    ["scripts/01_build_whitelist.py"],
    ["scripts/02_collect_sources.py"],
    ["scripts/03_pilot.py", "--yes"],
    [
        "scripts/04_generate.py",
        "freeze-prompt",
        "--model",
        "claude-sonnet-5-5",
        "--variant",
        "with_hints",
    ],
    ["scripts/04_generate.py", "estimate"],
    ["scripts/04_generate.py", "check"],
    ["scripts/04_generate.py", "submit", "--yes", "--max-cost-usd", "90"],
    ["scripts/04_generate.py", "status"],
    ["scripts/04_generate.py", "fetch"],
    ["scripts/04_generate.py", "submit", "--yes", "--max-cost-usd", "90"],
    ["scripts/04_generate.py", "fetch"],
    ["scripts/04_generate.py", "retry", "--yes", "--max-cost-usd", "90"],
    ["scripts/04_generate.py", "fetch"],
    ["scripts/04_generate.py", "cost"],
    ["scripts/05_filter_pairs.py"],
    ["scripts/05_filter_pairs.py", "--summarize-audit"],
    ["scripts/pack_for_gpu.py"],
]

GPU_STEPS = [
    ["scripts/gpu_1_check.py"],
    ["scripts/gpu_2_train.py", "--sanity"],
    ["scripts/gpu_2_train.py", "--run-name", "main"],
    ["scripts/gpu_3_pick_checkpoint.py", "--run-name", "main"],
    ["scripts/gpu_4_eval_fallback.py"],
    [
        "scripts/gpu_5_evaluate.py",
        "--systems",
        "copy",
        "fallback_only",
        "seq2seq_only",
        "seq2seq_hybrid",
        "teacher",
        "--report",
        "rehearsal/reports/eval_seq2seq.md",
    ],
    [
        "scripts/gpu_5_evaluate.py",
        "--systems",
        "llm_only",
        "llm_hybrid",
        "--report",
        "rehearsal/reports/eval_llm.md",
    ],
    [
        "scripts/gpu_5_evaluate.py",
        "--rescore",
        "--report",
        "rehearsal/reports/eval_all.md",
    ],
    ["scripts/gpu_5_evaluate.py", "--summarize-ratings"],
    ["scripts/pack_results.py"],
    ["scripts/summarize_results.py"],
    [
        "scripts/simplify.py",
        "--generator",
        "seq2seq",
        "--explain",
        "--input",
        "rehearsal/one_sentence.txt",
    ],
    [
        "scripts/simplify.py",
        "--generator",
        "local_llm",
        "--explain",
        "--input",
        "rehearsal/one_sentence.txt",
    ],
    [
        "scripts/simplify.py",
        "--generator",
        "none",
        "--explain",
        "--input",
        "rehearsal/one_sentence.txt",
    ],
]


def reset_rehearsal_folder() -> None:
    """Empty rehearsal/, keeping only the analysis cache."""
    kept = {}
    for name in KEPT_FILES:
        path = REHEARSAL_ROOT / name
        if path.exists():
            kept[name] = path.read_bytes()
    shutil.rmtree(REHEARSAL_ROOT, ignore_errors=True)
    for name, content in kept.items():
        path = REHEARSAL_ROOT / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


def write_placeholders() -> None:
    """Write the small few-shot file and the one-sentence input (rehearsal only)."""
    real = (PROMPTS_DIR / "fewshot.jsonl").read_text(encoding="utf-8").splitlines()
    REHEARSAL_FEWSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    placeholder = "\n".join(real[:PLACEHOLDER_FEWSHOT_PAIRS]) + "\n"
    REHEARSAL_FEWSHOT_PATH.write_text(placeholder, encoding="utf-8")


def write_one_sentence(root: Path) -> None:
    """Write one dev source to rehearsal/one_sentence.txt for the simplify step."""
    import json

    for text in (root / "rehearsal/data/sources.jsonl").read_text("utf-8").splitlines():
        record = json.loads(text)
        if record["split"] == "dev":
            (root / "rehearsal/one_sentence.txt").write_text(record["text"] + "\n")
            return
    raise SystemExit("No dev source in the rehearsal data.")


def run_steps(steps: list[list[str]], cwd: Path) -> None:
    """Run each script with uv in rehearsal mode; stop at the first failure."""
    environment = {**os.environ, REHEARSAL_ENV_VAR: "1"}
    for step in steps:
        command = ["uv", "run", "python", *step]
        print(f"\n=== {' '.join(step)}", flush=True)
        started = time.monotonic()
        result = subprocess.run(command, cwd=cwd, env=environment)
        seconds = time.monotonic() - started
        if result.returncode != 0:
            raise SystemExit(f"FAILED after {seconds:.0f} s: {' '.join(step)}")
        print(f"=== ok ({seconds:.0f} s)", flush=True)


def fresh_clone_run() -> None:
    """Clone the committed repository, unpack the bundle, run the GPU stage."""
    # On the real disk, under rehearsal/ (git-ignored): /tmp may be a small
    # RAM disk, too small for the clone's environment and checkpoints.
    REHEARSAL_ROOT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="clone-", dir=REHEARSAL_ROOT) as folder:
        clone = Path(folder) / "hebrew-simplify"
        print(f"\n### Fresh clone in {clone} (committed files only)")
        subprocess.run(
            ["git", "clone", "--quiet", str(REPO_ROOT), str(clone)], check=True
        )
        subprocess.run(["uv", "sync", "--quiet"], cwd=clone, check=True)
        (clone / "rehearsal").mkdir()
        subprocess.run(
            ["tar", "-xzf", str(REHEARSAL_BUNDLE_PATH), "-C", str(clone / "rehearsal")],
            check=True,
        )
        write_one_sentence(clone)
        run_steps(GPU_STEPS, clone)
    print("\n### Fresh-clone run passed.")


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument(
        "--only",
        choices=["data", "fresh-clone"],
        help="data: stop after the data steps; fresh-clone: only the clone run",
    )
    parser.add_argument("--no-fresh-clone", action="store_true")
    args = parser.parse_args()
    if args.only == "fresh-clone":
        fresh_clone_run()
        return
    reset_rehearsal_folder()
    write_placeholders()
    run_steps(DATA_STEPS, REPO_ROOT)
    if args.only == "data":
        print("\nData rehearsal passed.")
        return
    write_one_sentence(REPO_ROOT)
    run_steps(GPU_STEPS, REPO_ROOT)
    print("\nRehearsal passed.")
    if not args.no_fresh_clone:
        fresh_clone_run()


if __name__ == "__main__":
    sys.exit(main())
