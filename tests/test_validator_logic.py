"""Logic tests for validator, using a fake analyzer and fixed similarities.

The fake analyzer is a lookup table from sentence text to tokens, stored in
tests/fixtures/fake_analysis.json together with a tiny whitelist. Fixture
entries are referred to by key, so no Hebrew appears in this file.
"""

import json

import pytest

from hebsimp.config import (
    FIXTURES_DIR,
    MIN_SIMILARITY,
    SIMPLE_MAX_SENTENCES,
    SIMPLE_MAX_WORDS_PER_SENTENCE,
)
from hebsimp.records import (
    AnalyzedSentence,
    FailureReason,
    Token,
    analyzed_sentence_from_dict,
)
from hebsimp.validator import (
    check_names_kept,
    check_pair,
    check_sentence_count,
    check_sentence_lengths,
    digit_sequences,
    load_month_names,
    needs_simplifying,
    offlist_lemmas,
    validate_many,
)

GOOD_SIMILARITY = 0.9


def load_fixture() -> dict:
    path = FIXTURES_DIR / "fake_analysis.json"
    return json.loads(path.read_text(encoding="utf-8"))


FIXTURE = load_fixture()
WHITELIST = frozenset(FIXTURE["whitelist"])
SENTENCES = {}
for key, data in FIXTURE["sentences"].items():
    SENTENCES[key] = analyzed_sentence_from_dict(data)
BY_TEXT = {}
for sentence in SENTENCES.values():
    BY_TEXT[sentence.text] = sentence


def fake_analyze(texts: list[str]) -> list[AnalyzedSentence]:
    return [BY_TEXT[text] for text in texts]


def reasons_for(output_key: str, similarity: float = GOOD_SIMILARITY) -> set:
    result = check_pair(
        SENTENCES["source"], SENTENCES[output_key], similarity, WHITELIST
    )
    reasons = set()
    for failure in result.failures:
        reasons.add(failure.reason)
    return reasons


def test_good_output_passes() -> None:
    result = check_pair(
        SENTENCES["source"], SENTENCES["good_output"], GOOD_SIMILARITY, WHITELIST
    )
    assert result.passed
    assert result.failures == []
    assert result.similarity == GOOD_SIMILARITY


@pytest.mark.parametrize(
    ("output_key", "expected"),
    [
        ("offlist_output", {FailureReason.OFF_LIST_LEMMA}),
        ("missing_number_output", {FailureReason.NUMBER_MISSING}),
        ("missing_name_output", {FailureReason.NAME_MISSING}),
        ("source", {FailureReason.UNCHANGED}),
        # The Hebrew spelling of the name is gone too, so NAME_MISSING as well.
        (
            "latin_output",
            {FailureReason.OUTPUT_NOT_HEBREW, FailureReason.NAME_MISSING},
        ),
    ],
)
def test_each_check_in_isolation(output_key: str, expected: set) -> None:
    assert reasons_for(output_key) == expected


def test_meaning_drift_below_threshold() -> None:
    assert reasons_for("good_output", MIN_SIMILARITY - 0.01) == {
        FailureReason.MEANING_DRIFT
    }
    assert reasons_for("good_output", MIN_SIMILARITY) == set()


def test_all_failures_are_collected() -> None:
    reasons = reasons_for("missing_name_output", MIN_SIMILARITY - 0.1)
    assert reasons == {FailureReason.NAME_MISSING, FailureReason.MEANING_DRIFT}


def test_offlist_detail_names_the_lemma() -> None:
    result = check_pair(
        SENTENCES["source"], SENTENCES["offlist_output"], GOOD_SIMILARITY, WHITELIST
    )
    expected = offlist_lemmas(SENTENCES["offlist_output"], WHITELIST)
    assert len(expected) == 1
    assert result.failures[0].detail == expected[0]


def test_name_kept_when_tagging_changes() -> None:
    # The output tags the name as a common noun; it still counts as kept
    # and is not reported as an off-list lemma.
    assert reasons_for("name_with_prefix_output") == set()


def test_month_name_is_not_required_in_output() -> None:
    # The analyzer tags months as proper nouns; dropping one is not a
    # missing name, because the date's digits are checked separately.
    month = sorted(load_month_names())[0]
    month_token = Token(month, month, "PROPN", True, {})
    source = AnalyzedSentence(text=month, tokens=[month_token])
    output = AnalyzedSentence(text="", tokens=[])
    assert check_names_kept(source, output) is None


def test_blank_lemma_is_not_flagged_as_off_list() -> None:
    assert reasons_for("blank_lemma_output") == set()


def test_sentence_length_limit() -> None:
    word = SENTENCES["source"].tokens[0].surface
    ok = " ".join([word] * SIMPLE_MAX_WORDS_PER_SENTENCE) + "."
    too_long = " ".join([word] * (SIMPLE_MAX_WORDS_PER_SENTENCE + 1)) + "."
    assert check_sentence_lengths(ok) is None
    failure = check_sentence_lengths(ok + " " + too_long)
    assert failure.reason == FailureReason.SENTENCE_TOO_LONG


def test_sentence_count_limit() -> None:
    sentence = SENTENCES["short_on_list_source"].text
    assert check_sentence_count(" ".join([sentence] * SIMPLE_MAX_SENTENCES)) is None
    failure = check_sentence_count(" ".join([sentence] * (SIMPLE_MAX_SENTENCES + 1)))
    assert failure.reason == FailureReason.TOO_MANY_SENTENCES


def test_digit_sequences_ignore_thousands_commas() -> None:
    assert digit_sequences("1,000 and 3.5 and 2019") == ["1000", "3", "5", "2019"]


def test_needs_simplifying() -> None:
    assert not needs_simplifying(SENTENCES["short_on_list_source"], WHITELIST)
    assert needs_simplifying(SENTENCES["offlist_output"], WHITELIST)


def test_needs_simplifying_when_too_long() -> None:
    short = SENTENCES["short_on_list_source"]
    repeats = SIMPLE_MAX_WORDS_PER_SENTENCE // len(short.text.split()) + 1
    long_sentence = AnalyzedSentence(
        text=" ".join([short.text] * repeats), tokens=short.tokens * repeats
    )
    assert needs_simplifying(long_sentence, WHITELIST)


def test_validate_many_keeps_pair_order() -> None:
    keys = ["good_output", "missing_number_output", "offlist_output"]
    pairs = []
    for key in keys:
        pairs.append((SENTENCES["source"].text, SENTENCES[key].text))

    def fixed_similarities(sources: list[str], outputs: list[str]) -> list[float]:
        return [GOOD_SIMILARITY] * len(sources)

    results = validate_many(pairs, fake_analyze, fixed_similarities, WHITELIST)
    assert [result.passed for result in results] == [True, False, False]
    assert results[1].failures[0].reason == FailureReason.NUMBER_MISSING
    assert results[2].failures[0].reason == FailureReason.OFF_LIST_LEMMA


def test_name_with_a_wrong_lemma_counts_as_kept_by_its_spelling() -> None:
    # The analyzer gave this unknown name the lemma of another name.
    name = Token("(Gascoigne,", "Clayton", "PROPN", True)
    source = AnalyzedSentence("(Gascoigne, x)", [name])
    kept = AnalyzedSentence("GASCOIGNE y", [Token("gascoigne", "smith", "PROPN", True)])
    gone = AnalyzedSentence("He y", [Token("He", "he", "PRON", False)])
    assert check_names_kept(source, kept) is None
    assert check_names_kept(source, gone).detail == "Gascoigne"


def test_output_much_longer_than_source_fails() -> None:
    from hebsimp.validator import check_overall_length

    assert check_overall_length("a " * 10, "b " * 13) is None
    failure = check_overall_length("a " * 10, "b " * 14)
    assert failure.reason == FailureReason.TOO_LONG_OVERALL


def test_anti_omission_checks_catch_short_new_pronoun_and_dropped_nouns() -> None:
    from hebsimp.validator import ValidationProfile

    word_a = Token("אב", "אב", "NOUN", False)
    word_b = Token("גד", "גד", "NOUN", False)
    word_c = Token("הו", "הו", "NOUN", False)
    pron = Token("הוא", "הוא", "PRON", False)
    source = AnalyzedSentence("אב גד הו זח טו יא", [word_a, word_b, word_c])
    gutted = AnalyzedSentence("הוא זח", [pron])
    profile = ValidationProfile(
        name="news",
        whitelist=frozenset({"אב", "גד", "הו", "הוא"}),
        min_length_ratio=0.70,
        forbid_new_pronouns=True,
        min_noun_retention=0.70,
    )
    result = check_pair(source, gutted, GOOD_SIMILARITY, profile=profile)
    reasons = {f.reason for f in result.failures}
    assert FailureReason.TOO_SHORT_OVERALL in reasons
    assert FailureReason.NEW_PRONOUN in reasons
    assert FailureReason.NOUN_DROPPED in reasons


def test_new_pronoun_allowed_in_second_sentence_when_nouns_kept() -> None:
    from hebsimp.validator import ValidationProfile

    noun = Token("אב", "אב", "NOUN", False)
    verb = Token("גד", "גד", "VERB", False)
    dot = Token(".", ".", "PUNCT", False)
    pron = Token("הוא", "הוא", "PRON", False)
    source = AnalyzedSentence("אב גד הו זח", [noun, verb])
    split_ok = AnalyzedSentence("אב. הוא גד", [noun, dot, pron, verb])
    profile = ValidationProfile(
        name="news",
        whitelist=frozenset({"אב", "גד", "הוא"}),
        min_length_ratio=0.70,
        forbid_new_pronouns=True,
        min_noun_retention=1.0,
    )
    result = check_pair(source, split_ok, GOOD_SIMILARITY, profile=profile)
    assert result.passed


def test_kept_source_noun_requires_simplification_progress() -> None:
    from hebsimp.validator import ValidationProfile

    rare_noun = Token("נדיר", "נדיר", "NOUN", False)
    rare_verb = Token("פועל", "פועל", "VERB", False)
    easy_verb = Token("פשוט", "פשוט", "VERB", False)
    source = AnalyzedSentence("נדיר פועל", [rare_noun, rare_verb])
    lazy_edit = AnalyzedSentence("נדיר פועל.", [rare_noun, rare_verb])
    real_edit = AnalyzedSentence("נדיר פשוט", [rare_noun, easy_verb])
    profile = ValidationProfile(
        name="intermediate",
        whitelist=frozenset({"פשוט"}),
        max_kept_source_nouns=1,
        require_simplification_progress=True,
    )
    lazy_res = check_pair(source, lazy_edit, GOOD_SIMILARITY, profile=profile)
    assert FailureReason.NO_SIMPLIFICATION in {f.reason for f in lazy_res.failures}
    assert FailureReason.OFF_LIST_LEMMA in {f.reason for f in lazy_res.failures}

    good_res = check_pair(source, real_edit, GOOD_SIMILARITY, profile=profile)
    assert good_res.passed


def test_tense_shift_is_flagged_when_forbid_tense_shift_enabled() -> None:
    from hebsimp.validator import ValidationProfile

    pres_v = Token("פועל", "פעל", "VERB", False, {"Tense": "Pres"})
    past_v = Token("פעל", "פעל", "VERB", False, {"Tense": "Past"})
    noun = Token("דבר", "דבר", "NOUN", False)
    src = AnalyzedSentence("דבר פועל", [noun, pres_v])
    shifted = AnalyzedSentence("דבר פעל", [noun, past_v])
    profile = ValidationProfile(
        name="news",
        whitelist=frozenset({"דבר", "פעל"}),
        forbid_tense_shift=True,
    )
    res = check_pair(src, shifted, GOOD_SIMILARITY, profile=profile)
    assert FailureReason.TENSE_CHANGED in {f.reason for f in res.failures}
