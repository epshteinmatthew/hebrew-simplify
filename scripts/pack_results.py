"""Pack the GPU session's results into results_bundle.tar.gz.

Contents: models/best/ (the chosen model), reports/ and each run's
training logs, without the intermediate checkpoints. Copy the bundle off
the GPU machine before the session ends; then, on your machine:
    tar -xzf results_bundle.tar.gz

Usage:
    uv run python scripts/pack_results.py [--force]
"""

from hebsimp.cli import make_parser, print_mode
from hebsimp.handoff import (
    BYTES_PER_MB,
    RESULTS_BUNDLE_PATH,
    results_files,
    write_tarball,
)


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument("--force", action="store_true", help="rebuild the bundle")
    args = parser.parse_args()
    print_mode()
    files = results_files()
    if not files:
        raise SystemExit("Nothing to pack: no models/best/ and no reports/.")
    size = write_tarball(RESULTS_BUNDLE_PATH, files, args.force)
    print(
        f"Wrote {RESULTS_BUNDLE_PATH}: {len(files)} files, {size / BYTES_PER_MB:.0f} MB"
    )


if __name__ == "__main__":
    main()
