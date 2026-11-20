"""Tests for hebrew_text. Hebrew inputs live in tests/fixtures/."""

import json

import pytest

from hebsimp.config import FIXTURES_DIR, SOURCE_MAX_WORDS, SOURCE_MIN_WORDS
from hebsimp.hebrew_text import (
    count_words,
    hebrew_letter_ratio,
    is_clean_sentence,
    normalize_for_dedup,
    split_sentences,
)


def load_split_cases() -> list[dict]:
    path = FIXTURES_DIR / "split_sentences_cases.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def load_samples() -> dict[str, str]:
    path = FIXTURES_DIR / "text_samples.json"
    return json.loads(path.read_text(encoding="utf-8"))


SAMPLES = load_samples()


@pytest.mark.parametrize("case", load_split_cases(), ids=lambda case: case["name"])
def test_split_sentences(case: dict) -> None:
    assert split_sentences(case["paragraph"]) == case["sentences"]


def test_count_words() -> None:
    assert count_words("a b  c\td") == 4
    assert count_words("") == 0


def test_hebrew_letter_ratio() -> None:
    assert hebrew_letter_ratio(SAMPLES["half_hebrew_letters"]) == 0.5
    assert hebrew_letter_ratio(SAMPLES["clean_sentence"]) == 1.0
    assert hebrew_letter_ratio("2019 ...") == 0.0


def test_niqqud_ignored_in_letter_ratio() -> None:
    assert hebrew_letter_ratio(SAMPLES["with_niqqud"]) == 1.0


def test_normalize_removes_niqqud_and_punctuation() -> None:
    expected = SAMPLES["with_niqqud_normalized"]
    assert normalize_for_dedup(SAMPLES["with_niqqud"]) == expected


def test_normalize_turns_maqaf_into_space() -> None:
    expected = SAMPLES["with_maqaf_normalized"]
    assert normalize_for_dedup(SAMPLES["with_maqaf"]) == expected


def test_clean_sentence_accepted() -> None:
    assert is_clean_sentence(SAMPLES["clean_sentence"])


def test_mostly_latin_sentence_rejected() -> None:
    assert not is_clean_sentence(SAMPLES["mostly_latin"])


def test_missing_terminal_punctuation_rejected() -> None:
    assert not is_clean_sentence(SAMPLES["clean_sentence"].rstrip("."))


@pytest.mark.parametrize("character", list("=|{}[]<>"))
def test_markup_rejected(character: str) -> None:
    sentence = SAMPLES["clean_sentence"].replace(" ", f" {character} ", 1)
    assert not is_clean_sentence(sentence)


def test_length_limits() -> None:
    word = SAMPLES["clean_sentence"].split()[0]
    too_short = " ".join([word] * (SOURCE_MIN_WORDS - 1)) + "."
    shortest = " ".join([word] * SOURCE_MIN_WORDS) + "."
    longest = " ".join([word] * SOURCE_MAX_WORDS) + "."
    too_long = " ".join([word] * (SOURCE_MAX_WORDS + 1)) + "."
    assert not is_clean_sentence(too_short)
    assert is_clean_sentence(shortest)
    assert is_clean_sentence(longest)
    assert not is_clean_sentence(too_long)
