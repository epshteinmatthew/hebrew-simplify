"""Tests for the Step 4 batch logic, with fake clients and fake results.

No test calls the API.
"""

from types import SimpleNamespace

import pytest

import hebsimp.batch_runner as batch_runner
import hebsimp.claude_client as claude_client
from hebsimp.batch_runner import (
    check_not_submitted,
    chunk,
    drop_recovered_failures,
    retryable_failures,
    store_results,
    submit_chunk,
)
from hebsimp.jsonl_io import read_jsonl
from hebsimp.records import SourceSentence

SOURCES = {
    f"he-00000{n}": SourceSentence(f"he-00000{n}", "1", "t", f"text {n}", 10, [])
    for n in range(1, 4)
}


@pytest.fixture(autouse=True)
def data_in_tmp(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(claude_client, "SPEND_LEDGER_PATH", tmp_path / "ledger.jsonl")
    for name in ("MANIFEST_PATH", "RAW_PAIRS_PATH", "FAILURES_PATH"):
        path = tmp_path / getattr(batch_runner, name).name
        monkeypatch.setattr(batch_runner, name, path)


class FakeBatches:
    def __init__(self) -> None:
        self.created = []

    def create(self, requests):
        self.created.append(requests)
        return SimpleNamespace(id=f"batch-{len(self.created)}")


def fake_client() -> SimpleNamespace:
    return SimpleNamespace(messages=SimpleNamespace(batches=FakeBatches()))


def succeeded(source_id: str, text: str = "out") -> SimpleNamespace:
    message = SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)],
        stop_reason="end_turn",
        usage=SimpleNamespace(
            input_tokens=5,
            output_tokens=7,
            cache_read_input_tokens=100,
            cache_creation_input_tokens=0,
        ),
    )
    return SimpleNamespace(
        custom_id=source_id, result=SimpleNamespace(type="succeeded", message=message)
    )


def errored(source_id: str, error_type: str) -> SimpleNamespace:
    error = SimpleNamespace(type="error", error=SimpleNamespace(type=error_type))
    return SimpleNamespace(
        custom_id=source_id, result=SimpleNamespace(type="errored", error=error)
    )


def expired(source_id: str) -> SimpleNamespace:
    return SimpleNamespace(custom_id=source_id, result=SimpleNamespace(type="expired"))


def entry(batch_id: str = "batch-1", retry: bool = False) -> dict:
    return {"batch_id": batch_id, "model": "claude-sonnet-5-5", "retry": retry}


def test_chunk_keeps_order_and_size() -> None:
    assert chunk(list(range(5)), 2) == [[0, 1], [2, 3], [4]]


def test_submit_records_the_batch_and_refuses_a_second_time() -> None:
    client = fake_client()
    manifest = []
    requests = [{"custom_id": "he-000001", "params": {}}]
    submit_chunk(client, requests, manifest, model="m", digest="d", retry=False)
    assert batch_runner.load_manifest()[0]["source_ids"] == ["he-000001"]
    with pytest.raises(RuntimeError, match="twice"):
        submit_chunk(client, requests, manifest, model="m", digest="d", retry=False)
    assert len(client.messages.batches.created) == 1


def test_retry_round_allows_one_more_try_only() -> None:
    manifest = [{"source_ids": ["he-000001"], "retry": False}]
    check_not_submitted(["he-000001"], manifest, retry=True)
    manifest.append({"source_ids": ["he-000001"], "retry": True})
    with pytest.raises(RuntimeError):
        check_not_submitted(["he-000001"], manifest, retry=True)
    with pytest.raises(RuntimeError):
        check_not_submitted(["he-000001"], manifest, retry=False)


def test_results_are_matched_by_custom_id_not_position() -> None:
    results = [
        succeeded("he-000003", "three"),
        succeeded("he-000001", "one"),
        expired("he-000002"),
    ]
    assert store_results(results, SOURCES, entry()) == (2, 1)
    pairs = {r["id"]: r for r in read_jsonl(batch_runner.RAW_PAIRS_PATH)}
    assert pairs["he-000001"]["source"] == "text 1"
    assert pairs["he-000001"]["output"] == "one"
    assert pairs["he-000003"]["cache_read_input_tokens"] == 100
    # Fetching the same batch again writes nothing new.
    assert store_results(results, SOURCES, entry()) == (0, 0)


def test_only_server_errors_and_expired_are_retried() -> None:
    results = [
        errored("he-000001", "invalid_request_error"),
        errored("he-000002", "overloaded_error"),
        expired("he-000003"),
    ]
    store_results(results, SOURCES, entry())
    failures = read_jsonl(batch_runner.FAILURES_PATH)
    manifest = [{"source_ids": list(SOURCES), "retry": False}]
    assert retryable_failures(failures, manifest) == ["he-000002", "he-000003"]
    manifest.append({"source_ids": ["he-000002"], "retry": True})
    assert retryable_failures(failures, manifest) == ["he-000003"]


def test_every_id_ends_in_exactly_one_file_after_a_retry() -> None:
    store_results([expired("he-000001"), succeeded("he-000002")], SOURCES, entry())
    store_results([succeeded("he-000001")], SOURCES, entry("batch-2", retry=True))
    store_results([expired("he-000003")], SOURCES, entry())
    store_results([expired("he-000003")], SOURCES, entry("batch-3", retry=True))
    drop_recovered_failures()
    pairs = [r["id"] for r in read_jsonl(batch_runner.RAW_PAIRS_PATH)]
    failures = [r["id"] for r in read_jsonl(batch_runner.FAILURES_PATH)]
    assert sorted(pairs) == ["he-000001", "he-000002"]
    assert failures == ["he-000003"]


def test_fetch_records_the_cost_of_new_pairs_only() -> None:
    results = [succeeded("he-000001"), expired("he-000002")]
    store_results(results, SOURCES, entry())
    store_results(results, SOURCES, entry())
    ledger = read_jsonl(claude_client.SPEND_LEDGER_PATH)
    assert [line["requests"] for line in ledger] == [1]
