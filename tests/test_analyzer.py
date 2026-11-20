"""Tests for the raw-output conversion in analyzer, using the saved Step 0 output.

These do not load the model: docs/analyzer_raw_example.json is real model
output, so it pins down the structure the conversion relies on.
"""

import json

from hebsimp.analyzer import clean_lemma, sentence_from_raw
from hebsimp.config import ANALYZER_BLANK_LEMMA, DOCS_DIR


def load_raw_example() -> list[dict]:
    path = DOCS_DIR / "analyzer_raw_example.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_blank_and_empty_lemmas_become_none() -> None:
    assert clean_lemma(ANALYZER_BLANK_LEMMA) is None
    assert clean_lemma("") is None
    assert clean_lemma(None) is None
    assert clean_lemma(" x ") == "x"


def test_every_raw_token_becomes_a_token() -> None:
    for raw_sentence in load_raw_example():
        sentence = sentence_from_raw(raw_sentence)
        assert sentence.text == raw_sentence["text"]
        assert len(sentence.tokens) == len(raw_sentence["tokens"])


def test_token_fields_come_from_the_right_raw_fields() -> None:
    raw_sentence = load_raw_example()[1]
    sentence = sentence_from_raw(raw_sentence)
    for token, raw_token in zip(sentence.tokens, raw_sentence["tokens"], strict=True):
        assert token.surface == raw_token["token"]
        assert token.pos == raw_token["morph"]["pos"]
        assert token.features == raw_token["morph"]["feats"]
        assert token.is_proper_noun == (raw_token["morph"]["pos"] == "PROPN")


def test_example_contains_a_blank_lemma_mapped_to_none() -> None:
    # The Step 0 example has at least one placeholder lemma; it must not
    # leak through as a real lemma.
    found_blank = False
    for raw_sentence in load_raw_example():
        sentence = sentence_from_raw(raw_sentence)
        for token, raw_token in zip(
            sentence.tokens, raw_sentence["tokens"], strict=True
        ):
            if raw_token["lex"] == ANALYZER_BLANK_LEMMA:
                found_blank = True
                assert token.lemma is None
    assert found_blank
