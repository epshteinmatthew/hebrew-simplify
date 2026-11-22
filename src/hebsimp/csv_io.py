"""Write review CSVs that open with Hebrew intact in Excel and Google Sheets.

Every CSV in the project is saved as utf-8-sig: the leading byte-order mark
tells Excel the file is UTF-8, without which Hebrew shows as gibberish.
Writes are atomic and refuse to overwrite without force, like jsonl_io.

Example:
    write_csv_atomic(Path("data/x.csv"), ["id", "text"], [["he-000001", "..."]])
"""

import csv
import io
from collections.abc import Iterable
from pathlib import Path

from hebsimp.jsonl_io import write_lines_atomic

CSV_ENCODING = "utf-8-sig"


def csv_line(values: list) -> str:
    """Return one row as a CSV line, quoting as needed, ending in a newline."""
    buffer = io.StringIO()
    csv.writer(buffer, lineterminator="\n").writerow(values)
    return buffer.getvalue()


def write_csv_atomic(
    path: Path, header: list[str], rows: Iterable[list], force: bool = False
) -> int:
    """Write a header and rows as a utf-8-sig CSV; return the number of rows."""
    lines = [csv_line(header)]
    for row in rows:
        lines.append(csv_line(row))
    return write_lines_atomic(path, lines, force, encoding=CSV_ENCODING) - 1


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    """Return every row of a CSV as a dict keyed by the header."""
    with path.open(encoding=CSV_ENCODING, newline="") as file:
        return list(csv.DictReader(file))
