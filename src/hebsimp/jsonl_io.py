"""Read and write JSONL files (one JSON object per line).

Writes are atomic: the data goes to a temporary file that is renamed over the
target only when complete, so a crash never leaves a half-written output.
Existing outputs are never overwritten unless the caller passes force=True,
which keeps the scripts safe to rerun.

Example:
    write_jsonl_atomic(Path("data/x.jsonl"), [{"id": "he-000001"}])
    read_jsonl(Path("data/x.jsonl"))  ->  [{"id": "he-000001"}]

Hebrew is written as-is (ensure_ascii=False), not as \\u05d0 escapes, so the
files stay readable.
"""

import dataclasses
import json
import os
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

# rw-r--r--: owner can write, everyone can read.
NEW_FILE_PERMISSIONS = 0o644


def to_json_dict(record: Any) -> dict[str, Any]:
    """Return a dataclass record as a dict; pass dicts through unchanged."""
    if dataclasses.is_dataclass(record) and not isinstance(record, type):
        return dataclasses.asdict(record)
    if isinstance(record, dict):
        return record
    raise TypeError(
        f"Cannot write {type(record).__name__} as JSON; use a dict or a dataclass."
    )


def encode_line(record: Any) -> str:
    """Return one record as a JSON line, including the trailing newline."""
    return json.dumps(to_json_dict(record), ensure_ascii=False) + "\n"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Return every record in a JSONL file, skipping blank lines."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run the script that creates it first."
        )
    records = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"{path} line {line_number} is not valid JSON ({error}). "
                    "The file may be truncated; check the end of it."
                ) from error
    return records


def write_lines_atomic(
    path: Path, lines: Iterable[str], force: bool = False, encoding: str = "utf-8"
) -> int:
    """Write text lines to path via a temp file and rename; return the count.

    Each line must already end with a newline. CSVs pass encoding="utf-8-sig"
    (see csv_io).
    """
    if path.exists() and not force:
        raise FileExistsError(f"{path} already exists. Pass --force to overwrite it.")
    path.parent.mkdir(parents=True, exist_ok=True)
    # The temp file is in the same folder so the rename stays on one disk,
    # which is what makes it atomic.
    file_descriptor, temp_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    count = 0
    try:
        with os.fdopen(file_descriptor, "w", encoding=encoding) as file:
            for line in lines:
                file.write(line)
                count += 1
        # mkstemp makes the file readable only by its owner; use the normal
        # permissions a plain open() would give instead.
        os.chmod(temp_name, NEW_FILE_PERMISSIONS)
        os.replace(temp_name, path)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise
    return count


def write_jsonl_atomic(path: Path, records: Iterable[Any], force: bool = False) -> int:
    """Write records to path via a temp file and rename; return the count written."""
    lines = (encode_line(record) for record in records)
    return write_lines_atomic(path, lines, force)


def append_jsonl(path: Path, record: Any) -> None:
    """Append one record to path, flushing so a crash loses at most this line."""
    append_jsonl_many(path, [record])


def append_jsonl_many(path: Path, records: Iterable[Any]) -> None:
    """Append records to path, flushing to disk once at the end."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        for record in records:
            file.write(encode_line(record))
        file.flush()
        os.fsync(file.fileno())
