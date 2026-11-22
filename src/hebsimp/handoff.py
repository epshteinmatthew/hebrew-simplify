"""What moves between this machine and the GPU machine, and the GPU checks.

The GPU bundle carries only what the GPU session needs; the results bundle
carries back the chosen model, the reports and the training logs.

Example:
    bundle_files()  ->  [(Path(".../data/whitelist.txt"), "data/whitelist.txt"), ...]
    write_tarball(Path("gpu_bundle.tar.gz"), bundle_files())
"""

import shutil
import tarfile
from pathlib import Path

from hebsimp.config import (
    DATA_DIR,
    FEWSHOT_PATH,
    MODELS_DIR,
    PROMPTS_DIR,
    REPO_ROOT,
    REPORTS_DIR,
    RUN_ROOT,
)
from hebsimp.csv_io import read_csv_rows

GPU_BUNDLE_PATH = RUN_ROOT / "gpu_bundle.tar.gz"
RESULTS_BUNDLE_PATH = RUN_ROOT / "results_bundle.tar.gz"
BUNDLE_DATA_FILES = (
    "whitelist.txt",
    "lemma_counts.tsv",
    "sources.jsonl",
    "pairs_train.jsonl",
    "pairs_dev.jsonl",
    "pairs_test.jsonl",
    "pairs_rejected.jsonl",
    "gold_sources.csv",
    "DATASET.md",
)
# Never packed, whatever the file list says.
FORBIDDEN_NAMES = (".env",)
TRAINING_LOG_NAMES = ("train_log.jsonl", "run_info.json")
BYTES_PER_MB = 1024**2


def archive_name(path: Path) -> str:
    """Return the path inside a bundle: relative to the run folder, else the repo."""
    if path.is_relative_to(RUN_ROOT):
        return str(path.relative_to(RUN_ROOT))
    return str(path.relative_to(REPO_ROOT))


def bundle_files() -> list[Path]:
    """Return the files the GPU session needs; missing ones raise."""
    files = [DATA_DIR / name for name in BUNDLE_DATA_FILES]
    files += sorted(PROMPTS_DIR.glob("*.md")) + [FEWSHOT_PATH]
    missing = [str(path) for path in files if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing for the bundle: {', '.join(missing)}")
    return files


def results_files() -> list[Path]:
    """Return models/best, every report, and each run's training logs."""
    files = [path for path in (MODELS_DIR / "best").rglob("*") if path.is_file()]
    files += [path for path in REPORTS_DIR.rglob("*") if path.is_file()]
    for name in TRAINING_LOG_NAMES:
        files += sorted(MODELS_DIR.glob(f"*/{name}"))
    return files


def write_tarball(path: Path, files: list[Path], force: bool) -> int:
    """Write a .tar.gz of files (never .env); return its size in bytes."""
    if path.exists() and not force:
        raise FileExistsError(f"{path} exists. Pass --force to rebuild it.")
    temp = path.with_suffix(".tmp")
    with tarfile.open(temp, "w:gz") as tar:
        for file in files:
            if file.name in FORBIDDEN_NAMES:
                continue
            tar.add(file, arcname=archive_name(file))
    temp.replace(path)
    return path.stat().st_size


def audit_filled(path: Path) -> bool:
    """Return True when any row of the audit sheet has an answer."""
    if not path.exists():
        return False
    for row in read_csv_rows(path):
        if any(
            row[column].strip() for column in ("meaning_ok", "simple_ok", "fluent_ok")
        ):
            return True
    return False


def free_disk_gb(path: Path = REPO_ROOT) -> float:
    return shutil.disk_usage(path).free / 1024**3
