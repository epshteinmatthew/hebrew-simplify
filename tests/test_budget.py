"""Tests for the spending guard, with every data file in a temporary folder."""

import pytest

import hebsimp.batch_runner as batch_runner
import hebsimp.budget as budget
import hebsimp.claude_client as claude_client
from hebsimp.batch_runner import manifest_entry, save_manifest
from hebsimp.claude_client import GenerationResult
from hebsimp.jsonl_io import write_jsonl_atomic
from hebsimp.pilot import Job, raw_record

MODEL = "claude-sonnet-5-5"


@pytest.fixture(autouse=True)
def data_in_tmp(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(claude_client, "SPEND_LEDGER_PATH", tmp_path / "ledger.jsonl")
    for name in ("MANIFEST_PATH", "RAW_PAIRS_PATH", "FAILURES_PATH"):
        path = tmp_path / getattr(batch_runner, name).name
        monkeypatch.setattr(batch_runner, name, path)
        if hasattr(budget, name):
            monkeypatch.setattr(budget, name, path)
    monkeypatch.setattr(
        budget, "pilot_raw_path", lambda n: tmp_path / f"pilot{n}.jsonl"
    )
    monkeypatch.setattr(budget, "SPEND_LIMIT_USD", 1.0)


def pair(source_id: str) -> dict:
    return {
        "id": source_id,
        "output": "o",
        "model": MODEL,
        "stop_reason": "end_turn",
        "input_tokens": 0,
        "output_tokens": 100_000,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
    }


def test_unfetched_counts_only_unsettled_requests() -> None:
    save_manifest([manifest_entry("b1", ["a", "b", "c"], MODEL, "d", False)])
    write_jsonl_atomic(batch_runner.RAW_PAIRS_PATH, [pair("a")], force=True)
    failure = {"id": "b", "batch_id": "b1", "result_type": "expired"}
    write_jsonl_atomic(batch_runner.FAILURES_PATH, [failure], force=True)
    assert budget.unfetched_count() == 1
    # Once "b" is sent again in a retry batch, it is outstanding again.
    save_manifest(
        [
            manifest_entry("b1", ["a", "b", "c"], MODEL, "d", False),
            manifest_entry("b2", ["b"], MODEL, "d", True),
        ]
    )
    assert budget.unfetched_count() == 2


def test_spending_includes_pilot_and_outstanding_requests() -> None:
    # Pilot: one call of 100,000 output tokens = $1.00 at standard prices.
    result = GenerationResult("o", "end_turn", 0, 100_000, 0, 0)
    write_jsonl_atomic(
        budget.pilot_raw_path(budget.PILOT_ROUND),
        [raw_record(Job("a", MODEL, "plain"), result)],
        True,
    )
    assert budget.pilot_spend() == pytest.approx(1.0)
    claude_client.record_spend("03_pilot", MODEL, 1.0, 1)
    assert budget.billed_spend() == pytest.approx(1.0)
    # Before any fetch, a request is priced from the pilot at batch prices.
    assert budget.cost_per_request(MODEL, "plain") == pytest.approx(0.5)
    save_manifest([manifest_entry("b1", ["a", "b"], MODEL, "d", False)])
    assert budget.committed_spend(MODEL, "plain") == pytest.approx(2.0)
    assert budget.affordable_count(MODEL, "plain") == 0
