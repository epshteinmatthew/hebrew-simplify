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


def test_rungs_cascade_and_simplicity_ranking() -> None:
    from hebsimp.records import AnalyzedSentence, Token
    from hebsimp.validator import ValidationProfile

    rare_n = Token("נדיר", "נדיר", "NOUN", False)
    easy_v = Token("פשוט", "פשוט", "VERB", False)
    hard_v = Token("סבוך", "סבוך", "VERB", False)
    common_n = Token("רגיל", "רגיל", "NOUN", False)

    src = AnalyzedSentence("נדיר סבוך", [rare_n, hard_v])
    kept_rare_noun = AnalyzedSentence("נדיר פשוט", [rare_n, easy_v])
    simpler_all = AnalyzedSentence("רגיל פשוט", [common_n, easy_v])
    analyses = {
        src.text: src,
        kept_rare_noun.text: kept_rare_noun,
        simpler_all.text: simpler_all,
    }
    tools = LadderTools(
        analyze_function=lambda texts: [analyses[t] for t in texts],
        validate_function=lambda pairs: [],
        fallback_function=lambda s: SubstitutionResult(s.text, [], []),
        whitelist=frozenset({"פשוט", "רגיל"}),
        similarity_function=lambda srcs, outs: [0.9] * len(srcs),
        lemma_ranks={"רגיל": 10, "פשוט": 20, "נדיר": 9000, "סבוך": 8000},
    )
    beginner = ValidationProfile(
        name="beginner",
        whitelist=frozenset({"פשוט", "רגיל"}),
        max_kept_source_nouns=0,
    )
    intermediate = ValidationProfile(
        name="intermediate",
        whitelist=frozenset({"פשוט", "רגיל"}),
        max_kept_source_nouns=1,
        require_simplification_progress=True,
    )
    # Only kept_rare_noun is generated -> fails beginner, passes intermediate.
    res_inter = simplify(
        src.text,
        FakeGenerator({src.text: [kept_rare_noun.text]}),
        tools,
        rungs=(beginner, intermediate),
    )
    assert res_inter.path == SimplifyPath.MODEL
    assert res_inter.rung == "intermediate"

    # Both generated -> intermediate ranks simpler_all ahead of kept_rare_noun.
    res_ranked = simplify(
        src.text,
        FakeGenerator({src.text: [kept_rare_noun.text, simpler_all.text]}),
        tools,
        rungs=(intermediate,),
    )
    assert res_ranked.text == simpler_all.text
    assert res_ranked.rung == "intermediate"
