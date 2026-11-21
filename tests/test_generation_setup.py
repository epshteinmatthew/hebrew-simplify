"""Tests for the prompt builder, the API client helpers and the pilot logic.

No test calls the API: generation is replaced by fake functions and fake
response objects.
"""

from collections import Counter
from types import SimpleNamespace

import pytest

import hebsimp.claude_client as claude_client
from hebsimp.claude_client import (
    GenerationResult,
    cost_usd,
    request_params,
    result_from_message,
)
from hebsimp.config import GENERATION_MAX_TOKENS, PROMPT_CACHE_TTL
from hebsimp.pilot import (
    ComboSummary,
    Job,
    bucket_shares,
    choose_combo,
    evaluate,
    load_raw,
    make_jobs,
    run_jobs,
)
from hebsimp.prompt import build_system_prompt, build_user_message, load_fewshot
from hebsimp.records import SourceSentence, ValidationResult

SOURCE = SourceSentence("he-000001", "1", "title", "text words", 10, ["hard"])
RESULT = GenerationResult("out", "end_turn", 10, 20, 1000, 0)


def test_system_prompt_has_rules_then_every_example() -> None:
    prompt = build_system_prompt()
    assert prompt.startswith("You rewrite Hebrew sentences")
    for pair in load_fewshot():
        assert pair["source"] in prompt
        assert pair["simple"] in prompt


def test_user_message_variants() -> None:
    assert build_user_message(SOURCE, "plain") == "<sentence>text words</sentence>"
    hinted = build_user_message(SOURCE, "with_hints")
    assert hinted.endswith("<hard_words>hard</hard_words>")
    with pytest.raises(ValueError):
        build_user_message(SOURCE, "other")


def test_request_params_cache_the_system_prompt_and_send_no_temperature() -> None:
    params = request_params("claude-opus-5-5", "system", "user")
    assert params["max_tokens"] == GENERATION_MAX_TOKENS
    assert params["system"][0]["cache_control"]["ttl"] == PROMPT_CACHE_TTL
    assert "temperature" not in params


def test_result_from_message_joins_text_blocks_only() -> None:
    message = SimpleNamespace(
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text="a"),
            SimpleNamespace(type="text", text="b"),
        ],
        stop_reason="end_turn",
        usage=SimpleNamespace(
            input_tokens=1,
            output_tokens=2,
            cache_read_input_tokens=None,
            cache_creation_input_tokens=3,
        ),
    )
    assert result_from_message(message) == GenerationResult(
        "ab", "end_turn", 1, 2, 0, 3
    )


def test_cost_is_halved_in_batches() -> None:
    # 10 x 4 + 20 x 20 + 1000 x 0.20 = 640 dollars per million tokens.
    assert cost_usd(RESULT, "claude-opus-5-5", batch=False) == pytest.approx(0.00064)
    assert cost_usd(RESULT, "claude-opus-5-5", batch=True) == pytest.approx(0.00032)


def test_missing_key_says_what_to_do(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(claude_client, "ENV_PATH", tmp_path / ".env")
    with pytest.raises(RuntimeError, match="Copy .env.example"):
        claude_client.load_api_key()


def test_bucket_shares_add_up() -> None:
    assert bucket_shares(200) == [67, 67, 66]


def test_run_jobs_saves_results_and_skips_done_ones(tmp_path) -> None:
    raw_path = tmp_path / "raw.jsonl"
    jobs = make_jobs([SOURCE], ("m1", "m2"), ("plain",))
    calls = []

    def generate(model, variant, source):
        calls.append(model)
        if model == "m2" and len(calls) == 2:
            raise RuntimeError("boom")
        return RESULT

    errors = run_jobs(jobs, {SOURCE.id: SOURCE}, generate, raw_path, threads=1)
    assert len(errors) == 1
    assert set(load_raw(raw_path)) == {Job(SOURCE.id, "m1", "plain")}
    assert run_jobs(jobs, {SOURCE.id: SOURCE}, generate, raw_path, threads=1) == []
    assert calls == ["m1", "m2", "m2"]


def test_unfinished_output_fails_without_validation() -> None:
    jobs = [Job(SOURCE.id, "m", "plain"), Job(SOURCE.id, "m", "with_hints")]
    results = {
        jobs[0]: RESULT,
        jobs[1]: GenerationResult("cut", "max_tokens", 1, 1, 0, 0),
    }

    def fake_validate(pairs):
        assert pairs == [("text words", "out")]
        return [ValidationResult(True, [], 0.9)]

    outcomes = evaluate(jobs, results, {SOURCE.id: SOURCE}, fake_validate)
    assert outcomes[0].passed
    assert outcomes[1].reasons == ["STOP_MAX_TOKENS"]


def make_summary(model: str, pass_rate: float, cost: float) -> ComboSummary:
    return ComboSummary(
        model, "plain", 200, pass_rate, Counter(), 0.9, 1.0, 1, 1, cost, cost
    )


def test_choose_combo_prefers_cheaper_when_tied() -> None:
    summaries = [make_summary("a", 0.80, 100), make_summary("b", 0.78, 50)]
    assert choose_combo(summaries).model == "b"
    summaries = [make_summary("a", 0.80, 100), make_summary("b", 0.76, 50)]
    assert choose_combo(summaries).model == "a"


def test_choose_combo_prefers_plain_among_equal_cost() -> None:
    plain = ComboSummary("a", "plain", 200, 0.78, Counter(), 0.9, 1.0, 1, 1, 100, 100)
    # The hints variant projects slightly cheaper; the model is the same.
    hints = ComboSummary(
        "a", "with_hints", 200, 0.80, Counter(), 0.9, 1.0, 1, 1, 99, 99
    )
    assert choose_combo([hints, plain]).variant == "plain"
