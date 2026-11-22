"""Tests for Step 5: output cleaning, rejection, dedup, splits and the audit."""

import pytest

import hebsimp.pair_filter as pair_filter
from hebsimp.config import RANDOM_SEED
from hebsimp.dataset_card import GenerationInfo, dataset_card
from hebsimp.jsonl_io import read_jsonl
from hebsimp.pair_filter import (
    DUPLICATE_OUTPUT,
    STOP_REASON,
    audit_error_counts,
    clean_output,
    filter_pairs,
    make_cached_validator,
    pairs_path,
    wilson_interval,
)
from hebsimp.records import Failure, FailureReason, SourceSentence, ValidationResult
from hebsimp.splits import split_for_article, split_pairs
from hebsimp.whitelist import pick_random

# Pairs checked per split by the slow test (count).
SPLIT_CHECK_SAMPLE = 40


def test_clean_output_removes_only_wrappers() -> None:
    assert clean_output('  "<sentence>a b.</sentence>"\n') == "a b."
    assert clean_output("<simple>a.</simple>") == "a."
    assert clean_output('a "b" c.') == 'a "b" c.'
    assert clean_output("Here: a.\nNote: b.") == "Here: a.\nNote: b."


def raw(source_id: str, output: str, stop: str = "end_turn") -> dict:
    return {"id": source_id, "source": "w " * 10, "output": output, "stop_reason": stop}


def source(source_id: str, article: str) -> SourceSentence:
    return SourceSentence(
        source_id, article, "t", "w " * 10, 10, [], split_for_article(article)
    )


def fake_validate(pairs):
    results = []
    for _source, output in pairs:
        if output.startswith("bad"):
            failure = Failure(FailureReason.MEANING_DRIFT, "similarity 0.1")
            results.append(ValidationResult(False, [failure], 0.1))
        else:
            results.append(ValidationResult(True, [], 0.9))
    return results


def test_filter_rejects_with_reasons_and_dedups() -> None:
    records = [
        raw("a", "fine."),
        raw("b", "cut", stop="max_tokens"),
        raw("d", "bad."),
        raw("e", "fine!"),
    ]
    sources = {r["id"]: source(r["id"], "1") for r in records}
    valid, rejected = filter_pairs(records, sources, fake_validate)
    assert [pair["id"] for pair in valid] == ["a"]
    reasons = {pair["id"]: pair["reasons"] for pair in rejected}
    assert reasons == {
        "b": [STOP_REASON],
        "d": ["MEANING_DRIFT"],
        "e": [DUPLICATE_OUTPUT],
    }


def test_no_article_in_two_splits() -> None:
    pairs = []
    for n in range(4000):
        article = str(n % 400)
        pairs.append({"article_id": article, "split": split_for_article(article)})
    seen = {}
    for name, group in split_pairs(pairs).items():
        for pair in group:
            assert seen.setdefault(pair["article_id"], name) == name


def test_split_is_stable_and_roughly_90_5_5() -> None:
    names = [split_for_article(str(n)) for n in range(20_000)]
    assert split_for_article("12345") == split_for_article("12345")
    assert 0.88 < names.count("train") / len(names) < 0.92
    assert 0.04 < names.count("test") / len(names) < 0.06


def test_cached_validator_only_validates_new_pairs(tmp_path, monkeypatch) -> None:
    calls = []

    def counting_validate(pairs):
        calls.append(len(pairs))
        return fake_validate(pairs)

    monkeypatch.setattr(pair_filter, "validate_many", counting_validate)
    validate = make_cached_validator(tmp_path / "cache.jsonl", chunk_size=2)
    pairs = [("s", "fine."), ("s", "bad."), ("s", "ok.")]
    first = validate(pairs)
    assert calls == [2, 1]
    assert validate(pairs) == first
    assert calls == [2, 1]


def test_wilson_interval_contains_the_rate() -> None:
    low, high = wilson_interval(30, 300, 1.96)
    assert low < 0.10 < high
    assert wilson_interval(0, 300, 1.96)[0] == 0.0


def test_audit_counts_only_y_and_n() -> None:
    rows = [
        {"meaning_ok": "y", "simple_ok": "n", "fluent_ok": ""},
        {"meaning_ok": "N", "simple_ok": "y", "fluent_ok": "?"},
    ]
    counts = audit_error_counts(rows)
    assert counts == {"meaning_ok": (1, 2), "simple_ok": (1, 2), "fluent_ok": (0, 0)}


def test_dataset_card_counts_are_computed() -> None:
    valid = [
        {"article_id": "1", "n_words": 10, "split": "train"},
        {"article_id": "2", "n_words": 30, "split": "test"},
    ]
    splits = split_pairs(valid)
    rejected = [{"reasons": [STOP_REASON]}]
    generation = GenerationInfo("m", "plain", "abc", source_count=5)
    card = dataset_card(
        valid, rejected, splits, generation, ((8, 15), (16, 25), (26, 40))
    )
    assert "Valid pairs: 2 from 2 articles" in card
    assert f"{STOP_REASON}: 1" in card


@pytest.mark.slow
@pytest.mark.skipif(
    not pairs_path("train").exists(),
    reason="Splits not found. Run scripts/05_filter_pairs.py.",
)
def test_pairs_in_the_splits_pass_validate() -> None:
    # Validating every pair takes hours on CPU, so a seeded sample per split.
    from hebsimp.validator import validate_many

    pairs = []
    for name in ("train", "dev", "test"):
        records = read_jsonl(pairs_path(name))
        for record in pick_random(records, SPLIT_CHECK_SAMPLE, RANDOM_SEED):
            pairs.append((record["source"], record["output"]))
    for (source_text, output), result in zip(pairs, validate_many(pairs), strict=True):
        assert result.passed, (source_text, output, result.failures)
