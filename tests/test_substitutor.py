"""Logic tests for the fallback, with a fake analyzer, proposer and similarity.

The Hebrew words live in tests/fixtures/fallback_cases.json and are referred
to by key. The hard word is one adjective; each candidate replaces it.
"""

import json
from collections import Counter

import pytest

from hebsimp.config import FIXTURES_DIR, MIN_SIMILARITY
from hebsimp.records import (
    AnalyzedSentence,
    analyzed_sentence_from_dict,
    token_from_dict,
)
from hebsimp.substitutor import (
    MASK_PLACEHOLDER,
    FallbackTools,
    Rejection,
    Similarity,
    candidate_is_acceptable,
    find_hard_words,
    replace_token,
    substitute_hard_words,
)

FIXTURE = json.loads((FIXTURES_DIR / "fallback_cases.json").read_text("utf-8"))
WHITELIST = frozenset(FIXTURE["whitelist"])
RANKS = {lemma: rank for rank, (lemma, _n) in enumerate(FIXTURE["lemma_counts"], 1)}
SENTENCE = analyzed_sentence_from_dict(FIXTURE["sentence"])
SIMPLE = analyzed_sentence_from_dict(FIXTURE["simple_sentence"])
POSITION = FIXTURE["hard_position"]
HARD = SENTENCE.tokens[POSITION]
CANDIDATES = {key: token_from_dict(data) for key, data in FIXTURE["candidates"].items()}
GOOD = 0.9
LOW = MIN_SIMILARITY - 0.1
BOTH_GOOD = Similarity(sentence=GOOD, word=GOOD)


def with_candidate(key: str) -> AnalyzedSentence:
    """Return the sentence with the hard word replaced by a candidate."""
    candidate = CANDIDATES[key]
    tokens = list(SENTENCE.tokens)
    tokens[POSITION] = candidate
    return AnalyzedSentence(
        replace_token(SENTENCE, POSITION, candidate.surface), tokens
    )


ANALYSES = {SENTENCE.text: SENTENCE, SIMPLE.text: SIMPLE}
for key in CANDIDATES:
    ANALYSES[with_candidate(key).text] = with_candidate(key)


def make_tools(
    proposed: list[str],
    low_similarity: tuple[str, ...] = (),
    low_word_similarity: tuple[str, ...] = (),
) -> FallbackTools:
    """Return tools whose proposer offers the given candidate keys, in order."""

    def propose(masked: str, top_k: int) -> list[str]:
        assert MASK_PLACEHOLDER in masked
        return [CANDIDATES[key].surface for key in proposed]

    low_texts = {with_candidate(key).text for key in low_similarity}
    low_texts |= {CANDIDATES[key].surface for key in low_word_similarity}

    def similarity(originals: list[str], texts: list[str]) -> list[float]:
        return [LOW if text in low_texts else GOOD for text in texts]

    return FallbackTools(
        analyze_function=lambda texts: [ANALYSES[text] for text in texts],
        propose_function=propose,
        similarity_function=similarity,
        whitelist=WHITELIST,
        lemma_ranks=RANKS,
    )


def test_find_hard_words_returns_only_the_off_list_content_word() -> None:
    hard_words = find_hard_words(SENTENCE, WHITELIST, RANKS)
    assert [word.position for word in hard_words] == [POSITION]


def test_good_candidate_is_accepted() -> None:
    assert (
        candidate_is_acceptable(HARD, CANDIDATES["good"], BOTH_GOOD, WHITELIST) is None
    )


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        ("off_list", Rejection.NOT_ON_WHITELIST),
        ("pos_changed", Rejection.POS_CHANGED),
        ("prefixes_changed", Rejection.PREFIXES_CHANGED),
        ("agreement_changed", Rejection.AGREEMENT_CHANGED),
        ("same_lemma", Rejection.SAME_LEMMA),
        ("no_lemma", Rejection.NO_LEMMA),
    ],
)
def test_each_rule_rejects_what_it_should(key: str, expected: Rejection) -> None:
    assert (
        candidate_is_acceptable(HARD, CANDIDATES[key], BOTH_GOOD, WHITELIST) == expected
    )


def test_meaning_drift_is_rejected() -> None:
    similarity = Similarity(sentence=LOW, word=GOOD)
    reason = candidate_is_acceptable(HARD, CANDIDATES["good"], similarity, WHITELIST)
    assert reason == Rejection.MEANING_DRIFT


def test_a_word_with_a_different_meaning_is_rejected() -> None:
    similarity = Similarity(sentence=GOOD, word=LOW)
    reason = candidate_is_acceptable(HARD, CANDIDATES["good"], similarity, WHITELIST)
    assert reason == Rejection.WORD_MEANING_CHANGED


def test_low_word_similarity_skips_to_the_next_candidate() -> None:
    tools = make_tools(["good", "second_good"], low_word_similarity=("good",))
    result = substitute_hard_words(SENTENCE, tools)
    assert result.text == with_candidate("second_good").text
    assert result.rejections[Rejection.WORD_MEANING_CHANGED] == 1


def test_highest_ranked_acceptable_candidate_wins() -> None:
    tools = make_tools(["off_list", "pos_changed", "good", "second_good"])
    result = substitute_hard_words(SENTENCE, tools)
    assert result.text == with_candidate("good").text
    assert len(result.changes) == 1
    assert result.changes[0].old_word == HARD.surface
    assert result.changes[0].new_word == CANDIDATES["good"].surface
    assert result.remaining_hard_words == []
    assert result.rejections == Counter(
        {Rejection.NOT_ON_WHITELIST: 1, Rejection.POS_CHANGED: 1}
    )


def test_low_similarity_skips_to_the_next_candidate() -> None:
    tools = make_tools(["good", "second_good"], low_similarity=("good",))
    result = substitute_hard_words(SENTENCE, tools)
    assert result.text == with_candidate("second_good").text


def test_word_with_no_acceptable_candidate_is_left_unchanged() -> None:
    tools = make_tools(["off_list", "agreement_changed", "latin"])
    result = substitute_hard_words(SENTENCE, tools)
    assert result.text == SENTENCE.text
    assert result.changes == []
    assert result.remaining_hard_words == [HARD.lemma]


def test_sentence_with_no_hard_words_comes_back_identical() -> None:
    result = substitute_hard_words(SIMPLE, make_tools(["good"]))
    assert result.text == SIMPLE.text
    assert result.changes == []


def test_a_word_with_niqqud_is_found_and_replaced_whole() -> None:
    marked = analyzed_sentence_from_dict(FIXTURE["niqqud_sentence"])
    replaced = replace_token(marked, POSITION, CANDIDATES["good"].surface)
    assert replaced == with_candidate("good").text
