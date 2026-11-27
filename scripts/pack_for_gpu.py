"""Pack what the GPU session needs into gpu_bundle.tar.gz (never .env).

Contents: data/whitelist.txt, data/lemma_counts.tsv, data/sources.jsonl,
data/pairs_*.jsonl, data/gold_sources.csv, data/DATASET.md and prompts/.
On the GPU machine, unpack it in the repository folder:
    tar -xzf gpu_bundle.tar.gz

Usage:
    uv run python scripts/pack_for_gpu.py [--force]
"""

from pathlib import Path

from hebsimp.cli import make_parser, print_mode
from hebsimp.config import (
    NEWS_SOURCES_PATH,
    PROMPTS_DIR,
    REPORTS_DIR,
    RUN_ROOT,
)
from hebsimp.handoff import (
    BYTES_PER_MB,
    GPU_BUNDLE_PATH,
    audit_filled,
    bundle_files,
    write_tarball,
)
from hebsimp.whitelist import LEMMA_COUNTS_PATH, WHITELIST_PATH


def news_bundle_files() -> list[Path]:
    files = [
        WHITELIST_PATH,
        LEMMA_COUNTS_PATH,
        NEWS_SOURCES_PATH,
        PROMPTS_DIR / "news_system.md",
    ]
    missing = [str(p) for p in files if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing for news bundle: {', '.join(missing)}")
    return files


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument("--force", action="store_true", help="rebuild the bundle")
    parser.add_argument(
        "--news",
        action="store_true",
        help="pack Track 2 A1-N1 news retraining files into news_gpu_bundle.tar.gz",
    )
    args = parser.parse_args()
    print_mode()
    if args.news:
        out_path = RUN_ROOT / "news_gpu_bundle.tar.gz"
        files = news_bundle_files()
        size = write_tarball(out_path, files, args.force)
        print(f"Wrote {out_path}: {len(files)} files, {size / BYTES_PER_MB:.1f} MB")
        return
    if not audit_filled(REPORTS_DIR / "audit_sample.csv"):
        print(
            "WARNING: the human audit (reports/audit_sample.csv) is not filled in, "
            "so the data has not been checked by a person. Fill it in, run "
            "05_filter_pairs.py --summarize-audit, then pack again with --force."
        )
    files = bundle_files()
    size = write_tarball(GPU_BUNDLE_PATH, files, args.force)
    print(f"Wrote {GPU_BUNDLE_PATH}: {len(files)} files, {size / BYTES_PER_MB:.1f} MB")


if __name__ == "__main__":
    main()
