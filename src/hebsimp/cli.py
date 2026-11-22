"""Pieces every script shares: the argument parser and the review report.

Every script accepts --rehearsal (read by config.py at import time; the
parser only has to accept it) and writes a review report to reports/.

Example:
    parser = make_parser(__doc__)
    write_report("speed.md", ["# Speed", "", "..."])
    ->  writes reports/speed.md and prints its path
"""

import argparse
from pathlib import Path

from hebsimp.config import REHEARSAL, REHEARSAL_FLAG, REPORTS_DIR
from hebsimp.jsonl_io import write_lines_atomic


def make_parser(doc: str | None) -> argparse.ArgumentParser:
    """Return a parser that shows the script's docstring and accepts --rehearsal."""
    parser = argparse.ArgumentParser(
        description=doc, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_rehearsal_option(parser)
    return parser


def add_rehearsal_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        REHEARSAL_FLAG,
        action="store_true",
        help="run on tiny inputs with fakes, reading and writing under rehearsal/",
    )


def print_mode() -> None:
    if REHEARSAL:
        print("REHEARSAL MODE: tiny inputs and fakes, files under rehearsal/.")


def write_report(name: str, lines: list[str]) -> Path:
    """Write a markdown report to reports/ (always replaced); print its path."""
    path = REPORTS_DIR / name
    write_lines_atomic(path, ["\n".join(lines) + "\n"], force=True)
    print(f"Report: {path}")
    return path
