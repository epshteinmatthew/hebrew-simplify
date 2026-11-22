"""Ladder tests: one per rung, with a fake generator, fallback and validator.

Sentences come from tests/fixtures/fallback_cases.json (see
test_substitutor.py): one needs simplifying, one is already simple.
Generator candidates are placeholder strings; the fake validator passes
exactly the texts in its "good" set.
"""

from test_substitutor import HARD, SENTENCE, SIMPLE, WHITELIST

from hebsimp.generators import FakeGenerator
from hebsimp.records import Failure, FailureReason, ValidationResult
from hebsimp.simplifier import LadderTools, SimplifyPath, simplify, simplify_many
from hebsimp.substitutor import Change, SubstitutionResult

FALLBACK_TEXT = "fallback output"
GOOD_MODEL_TEXT = "good model output"
BAD_MODEL_TEXT = "bad model output"


def verdict(passed: bool) -> ValidationResult:
    failures = [] if passed else [Failure(FailureReason.OFF_LIST_LEMMA, "x")]
    return ValidationResult(passed, failures, 0.9)


def make_tools(good: set[str], fallback_changes: bool) -> LadderTools:
    analyses = {SENTENCE.text: SENTENCE, SIMPLE.text: SIMPLE}

    def fallback(sentence):
        if not fallback_changes:
            return SubstitutionResult(sentence.text, [], [HARD.lemma])
        return SubstitutionResult(FALLBACK_TEXT, [Change(3, HARD.surface, "x")], [])

    return LadderTools(
        analyze_function=lambda texts: [analyses[text] for text in texts],
        validate_function=lambda pairs: [verdict(out in good) for _src, out in pairs],
        fallback_function=fallback,
        whitelist=WHITELIST,
    )


def generator(*candidates: str) -> FakeGenerator:
    return FakeGenerator({SENTENCE.text: list(candidates)})


def test_rung_1_already_simple_is_returned_unchanged() -> None:
    tools = make_tools(good=set(), fallback_changes=True)
    result = simplify(SIMPLE.text, generator(GOOD_MODEL_TEXT), tools)
    assert result.path == SimplifyPath.ALREADY_SIMPLE
    assert result.text == SIMPLE.text


def test_rung_2_first_passing_model_candidate_is_used() -> None:
    tools = make_tools(good={GOOD_MODEL_TEXT}, fallback_changes=True)
    result = simplify(SENTENCE.text, generator(BAD_MODEL_TEXT, GOOD_MODEL_TEXT), tools)
    assert result.path == SimplifyPath.MODEL
    assert result.text == GOOD_MODEL_TEXT
    assert [failure.text for failure in result.failures] == [BAD_MODEL_TEXT]


def test_rung_3_fallback_is_used_when_no_model_candidate_passes() -> None:
    tools = make_tools(good={FALLBACK_TEXT}, fallback_changes=True)
    result = simplify(SENTENCE.text, generator(BAD_MODEL_TEXT), tools)
    assert result.path == SimplifyPath.FALLBACK
    assert result.text == FALLBACK_TEXT
    assert len(result.changes) == 1


def test_rung_4_partial_when_fallback_changed_words_but_did_not_pass() -> None:
    tools = make_tools(good=set(), fallback_changes=True)
    result = simplify(SENTENCE.text, generator(), tools)
    assert result.path == SimplifyPath.PARTIAL
    assert result.text == FALLBACK_TEXT
    assert [failure.origin for failure in result.failures] == ["fallback"]


def test_rung_5_unchanged_when_nothing_worked() -> None:
    tools = make_tools(good=set(), fallback_changes=False)
    result = simplify(SENTENCE.text, generator(BAD_MODEL_TEXT), tools)
    assert result.path == SimplifyPath.UNCHANGED
    assert result.text == SENTENCE.text
    assert result.remaining_hard_words == [HARD.lemma]


def test_simplify_many_keeps_order_across_rungs() -> None:
    tools = make_tools(good={GOOD_MODEL_TEXT}, fallback_changes=True)
    results = simplify_many(
        [SIMPLE.text, SENTENCE.text], generator(GOOD_MODEL_TEXT), tools
    )
    assert [r.path for r in results] == [
        SimplifyPath.ALREADY_SIMPLE,
        SimplifyPath.MODEL,
    ]
