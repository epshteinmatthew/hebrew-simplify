"""Pack what the GPU session needs into gpu_bundle.tar.gz (never .env).

Contents: data/whitelist.txt, data/lemma_counts.tsv, data/sources.jsonl,
data/pairs_*.jsonl, data/gold_sources.csv, data/DATASET.md and prompts/.
On the GPU machine, unpack it in the repository folder:
    tar -xzf gpu_bundle.tar.gz

Usage:
    uv run python scripts/pack_for_gpu.py [--force]
"""

from hebsimp.cli import make_parser, print_mode
from hebsimp.config import REPORTS_DIR
from hebsimp.handoff import (
    BYTES_PER_MB,
    GPU_BUNDLE_PATH,
    audit_filled,
    bundle_files,
    write_tarball,
)


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument("--force", action="store_true", help="rebuild the bundle")
    args = parser.parse_args()
    print_mode()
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
