"""Write reports/SUMMARY.md: the evaluation results side by side.

Reads only what scripts/gpu_5_evaluate.py saved in reports/ (metrics,
outputs, verdicts and the rating sheet), so it runs on CPU, anywhere.
Contents: one table of all evaluated systems per dataset, the ladder path
distribution of each hybrid, 10 examples where the systems disagree, the
human ratings if filled in, and the top failure reasons of seq2seq_hybrid.

Usage:
    uv run python scripts/summarize_results.py [--force]
"""

from hebsimp.cli import make_parser, print_mode
from hebsimp.config import REPORTS_DIR
from hebsimp.jsonl_io import write_lines_atomic
from hebsimp.summary import summary_lines

SUMMARY_PATH = REPORTS_DIR / "SUMMARY.md"


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument("--force", action="store_true", help="replace SUMMARY.md")
    args = parser.parse_args()
    print_mode()
    write_lines_atomic(SUMMARY_PATH, ["\n".join(summary_lines()) + "\n"], args.force)
    print(f"Wrote {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
