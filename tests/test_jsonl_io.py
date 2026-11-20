"""Tests for jsonl_io: round trips, Hebrew, atomic writes and the --force guard."""

from dataclasses import dataclass
from pathlib import Path

import pytest

from hebsimp.config import FIXTURES_DIR
from hebsimp.jsonl_io import append_jsonl, read_jsonl, write_jsonl_atomic


@dataclass(frozen=True)
class Example:
    id: str
    count: int


def load_hebrew_line() -> str:
    """Return the first smoke-test sentence, so no Hebrew is typed in code."""
    return (
        (FIXTURES_DIR / "smoke_sentences.txt")
        .read_text(encoding="utf-8")
        .splitlines()[0]
    )


def test_write_then_read_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "out.jsonl"
    records = [{"id": "a", "n": 1}, {"id": "b", "n": 2}]
    assert write_jsonl_atomic(path, records) == 2
    assert read_jsonl(path) == records


def test_dataclass_records_are_written_as_dicts(tmp_path: Path) -> None:
    path = tmp_path / "out.jsonl"
    write_jsonl_atomic(path, [Example(id="a", count=3)])
    assert read_jsonl(path) == [{"id": "a", "count": 3}]


def test_hebrew_is_stored_unescaped(tmp_path: Path) -> None:
    path = tmp_path / "out.jsonl"
    hebrew = load_hebrew_line()
    write_jsonl_atomic(path, [{"text": hebrew}])
    raw = path.read_text(encoding="utf-8")
    assert hebrew in raw
    assert "\\u05" not in raw
    assert read_jsonl(path) == [{"text": hebrew}]


def test_existing_file_is_not_overwritten_without_force(tmp_path: Path) -> None:
    path = tmp_path / "out.jsonl"
    write_jsonl_atomic(path, [{"id": "old"}])
    with pytest.raises(FileExistsError, match="--force"):
        write_jsonl_atomic(path, [{"id": "new"}])
    assert read_jsonl(path) == [{"id": "old"}]


def test_force_overwrites(tmp_path: Path) -> None:
    path = tmp_path / "out.jsonl"
    write_jsonl_atomic(path, [{"id": "old"}])
    write_jsonl_atomic(path, [{"id": "new"}], force=True)
    assert read_jsonl(path) == [{"id": "new"}]


def test_failed_write_leaves_no_file_and_no_temp_file(tmp_path: Path) -> None:
    path = tmp_path / "out.jsonl"

    def records_that_fail():
        yield {"id": "a"}
        raise RuntimeError("simulated crash")

    with pytest.raises(RuntimeError):
        write_jsonl_atomic(path, records_that_fail())
    assert list(tmp_path.iterdir()) == []


def test_unwritable_record_type_raises(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="dict or a dataclass"):
        write_jsonl_atomic(tmp_path / "out.jsonl", [("a", 1)])


def test_append_adds_lines(tmp_path: Path) -> None:
    path = tmp_path / "sub" / "out.jsonl"
    append_jsonl(path, {"id": "a"})
    append_jsonl(path, Example(id="b", count=2))
    assert read_jsonl(path) == [{"id": "a"}, {"id": "b", "count": 2}]


def test_read_skips_blank_lines(tmp_path: Path) -> None:
    path = tmp_path / "out.jsonl"
    path.write_text('{"id": "a"}\n\n{"id": "b"}\n', encoding="utf-8")
    assert read_jsonl(path) == [{"id": "a"}, {"id": "b"}]


def test_read_reports_truncated_line(tmp_path: Path) -> None:
    path = tmp_path / "out.jsonl"
    path.write_text('{"id": "a"}\n{"id": "b', encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        read_jsonl(path)


def test_read_missing_file_says_what_to_do(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Run the script"):
        read_jsonl(tmp_path / "missing.jsonl")
