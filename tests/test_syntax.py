"""Fast unit tests for UD syntactic complexity metrics and validation."""

from __future__ import annotations

from hebsimp.news_pipeline import training_filter_profiles
from hebsimp.records import AnalyzedSentence, FailureReason, Token
from hebsimp.simplifier import simplicity_rank_key
from hebsimp.syntax import measure_syntax, split_analyzed_sentences
from hebsimp.validator import (
    ValidationProfile,
    check_register_and_voice,
    check_syntax_complexity,
    circumlocution_profile,
    needs_simplifying,
    profile_by_name,
)


def test_measure_syntax_splits_sentences_and_ignores_cross_period_parataxis() -> None:
    # Mirrors real dictabert-joint output: sentence 2 verb points to sentence 1
    # root via `parataxis`, which should NOT count as a subordinate clause or
    # inflate sentence-2 tree depth.
    tokens = [
        Token("השר", "שר", "NOUN", False, {}, dep_func="nsubj", dep_head_idx=1),
        Token("דיבר", "דיבר", "VERB", False, {}, dep_func="root", dep_head_idx=-1),
        Token("אתמול", "אתמול", "ADV", False, {}, dep_func="advmod", dep_head_idx=1),
        Token(".", ".", "PUNCT", False, {}, dep_func="punct", dep_head_idx=5),
        Token("הממשלה", "ממשלה", "NOUN", False, {}, dep_func="nsubj", dep_head_idx=5),
        Token("אישרה", "אישר", "VERB", False, {}, dep_func="parataxis", dep_head_idx=1),
        Token("חוק", "חוק", "NOUN", False, {}, dep_func="obj", dep_head_idx=5),
        Token("חדש", "חדש", "ADJ", False, {}, dep_func="amod", dep_head_idx=6),
        Token(".", ".", "PUNCT", False, {}, dep_func="punct", dep_head_idx=1),
    ]
    sent = AnalyzedSentence("השר דיבר אתמול. הממשלה אישרה חוק חדש.", tokens)
    segs = split_analyzed_sentences(sent)
    assert len(segs) == 2

    m = measure_syntax(sent)
    assert m.sentence_count == 2
    assert m.subordinate_clauses == 0
    assert m.max_subclauses_per_sent == 0
    assert m.smixut_count == 0
    # In sentence 2: חדש(7) -> חוק(6) -> אישרה(5) = depth 3 (not chained to idx 1).
    assert m.max_tree_depth == 3


def test_measure_syntax_counts_subclauses_smixut_and_passives() -> None:
    tokens = [
        Token("הצעת", "הצעה", "NOUN", False, {}, dep_func="nsubj", dep_head_idx=3),
        Token(
            "החוק",
            "חוק",
            "NOUN",
            False,
            {},
            dep_func="compound:smixut",
            dep_head_idx=0,
        ),
        Token(
            "שאושרו", "אושר", "VERB", False, {}, dep_func="acl:relcl", dep_head_idx=0
        ),
        Token("נדונה", "נדון", "VERB", False, {}, dep_func="root", dep_head_idx=-1),
        Token(
            "שנטען", "נטען", "VERB", False, {}, dep_func="csubj:pass", dep_head_idx=3
        ),
        Token(".", ".", "PUNCT", False, {}, dep_func="punct", dep_head_idx=3),
    ]
    sent = AnalyzedSentence("הצעת החוק שאושרו נדונה שנטען.", tokens)
    m = measure_syntax(sent)
    assert m.sentence_count == 1
    assert m.subordinate_clauses == 2
    assert m.max_subclauses_per_sent == 2
    assert m.smixut_count == 1
    assert m.passive_clause_count == 1


def test_syntax_validation_triggers_simplification_and_prefers_flatter_syntax() -> None:
    nested = AnalyzedSentence(
        "האיש שאמר שהחוק שעבר טוב.",
        [
            Token("האיש", "איש", "NOUN", False, {}),
            Token("שאמר", "אמר", "VERB", False, {}, dep_func="acl:relcl"),
            Token("שהחוק", "חוק", "NOUN", False, {}, dep_func="ccomp"),
            Token("שעבר", "עבר", "VERB", False, {}, dep_func="acl:relcl"),
            Token("טוב", "טוב", "ADJ", False, {}),
            Token(".", ".", "PUNCT", False, {}),
        ],
    )
    flat = AnalyzedSentence(
        "האיש אמר שהחוק טוב.",
        [
            Token("האיש", "איש", "NOUN", False, {}),
            Token("אמר", "אמר", "VERB", False, {}),
            Token("שהחוק", "חוק", "NOUN", False, {}, dep_func="ccomp"),
            Token("טוב", "טוב", "ADJ", False, {}),
            Token(".", ".", "PUNCT", False, {}),
        ],
    )
    wl = frozenset({"איש", "אמר", "חוק", "עבר", "טוב"})
    prof = ValidationProfile(name="a1", whitelist=wl, max_subclauses_per_sent=1)
    assert needs_simplifying(nested, profile=prof) is True
    assert needs_simplifying(flat, profile=prof) is False

    fail = check_syntax_complexity(
        nested, max_subclauses_per_sent=1, max_smixut_per_sent=None
    )
    assert fail is not None and fail.reason == FailureReason.TOO_COMPLEX_SYNTAX
    assert (
        check_syntax_complexity(
            flat, max_subclauses_per_sent=1, max_smixut_per_sent=None
        )
        is None
    )

    assert simplicity_rank_key(flat, 0.85, wl, None) < simplicity_rank_key(
        nested, 0.90, wl, None
    )


def test_measure_syntax_detects_passive_agent_clitics_and_literary_register() -> None:
    # Formal sentence: literary CCONJ אולם, NOUN+clitic נסיעתם, passive agent על ידי,
    # literary purpose על מנת; ADP+clitic שלו must NOT count as bound noun clitic.
    formal_tokens = [
        Token("אולם", "אולם", "CCONJ", False, {}),
        Token("נסיעתם", "נסיעה", "NOUN", False, {}, has_suffix=True),
        Token("שלו", "של", "ADP", False, {}, has_suffix=True),
        Token("בוטלה", "בוטל", "VERB", False, {}),
        Token("על", "על", "ADP", False, {}),
        Token("ידי", "יד", "NOUN", False, {}),
        Token("השר", "שר", "NOUN", False, {}),
        Token("על", "על", "ADP", False, {}),
        Token("מנת", "מנת", "ADP", False, {}),
        Token("להגן", "הגן", "VERB", False, {}),
        Token(".", ".", "PUNCT", False, {}),
    ]
    formal = AnalyzedSentence(
        "אולם נסיעתם שלו בוטלה על ידי השר על מנת להגן.", formal_tokens
    )
    m = measure_syntax(formal)
    assert m.literary_register_count == 2  # אולם + על מנת
    assert m.bound_clitic_count == 1  # נסיעתם (not שלו)
    assert m.passive_agent_count == 1  # על ידי
    assert m.passive_total == 1

    # NOUN אולם ("hall") must NOT be flagged as literary CCONJ אולם.
    hall = AnalyzedSentence(
        "האולם גדול.",
        [
            Token("האולם", "אולם", "NOUN", False, {}),
            Token("גדול", "גדול", "ADJ", False, {}),
            Token(".", ".", "PUNCT", False, {}),
        ],
    )
    assert measure_syntax(hall).literary_register_count == 0


def test_register_and_voice_validation_and_ranking_tiebreaker() -> None:
    wl = frozenset({"נסיעה", "של", "הוא", "שר", "ביטל", "בוטל"})
    formal = AnalyzedSentence(
        "נסיעתם בוטלה על ידי השר.",
        [
            Token("נסיעתם", "נסיעה", "NOUN", False, {}, has_suffix=True),
            Token("בוטלה", "בוטל", "VERB", False, {}),
            Token("על", "על", "ADP", False, {}),
            Token("ידי", "יד", "NOUN", False, {}),
            Token("השר", "שר", "NOUN", False, {}),
            Token(".", ".", "PUNCT", False, {}),
        ],
    )
    plain = AnalyzedSentence(
        "השר ביטל הנסיעה שלהם.",
        [
            Token("השר", "שר", "NOUN", False, {}),
            Token("ביטל", "ביטל", "VERB", False, {}),
            Token("הנסיעה", "נסיעה", "NOUN", False, {}),
            Token("שלהם", "של", "ADP", False, {}, has_suffix=True),
            Token(".", ".", "PUNCT", False, {}),
        ],
    )
    fail = check_register_and_voice(
        formal,
        max_passives_per_sent=0,
        max_bound_clitics_per_sent=0,
        forbid_literary_register=True,
    )
    assert fail is not None and fail.reason == FailureReason.REGISTER_TOO_FORMAL
    assert (
        check_register_and_voice(
            plain,
            max_passives_per_sent=0,
            max_bound_clitics_per_sent=0,
            forbid_literary_register=True,
        )
        is None
    )

    prof = ValidationProfile(
        name="a1",
        whitelist=wl,
        max_passives_per_sent=0,
        max_bound_clitics_per_sent=0,
        forbid_literary_register=True,
    )
    assert needs_simplifying(formal, profile=prof) is True
    assert needs_simplifying(plain, profile=prof) is False
    assert simplicity_rank_key(plain, 0.85, wl, None) < simplicity_rank_key(
        formal, 0.90, wl, None
    )


def test_cefr_profile_progression_across_levels() -> None:
    p_a1 = profile_by_name("a1")
    p_a2 = profile_by_name("a2")
    p_b1 = profile_by_name("b1")
    p_b2 = profile_by_name("b2")
    p_c1 = profile_by_name("c1")

    assert p_a1.max_passives_per_sent == 0
    assert p_a2.max_passives_per_sent == 1
    assert p_a1.forbid_literary_register is True
    assert p_a2.forbid_literary_register is True
    assert p_b2.forbid_literary_register is False
    assert (
        p_a1.max_subclauses_per_sent
        <= p_a2.max_subclauses_per_sent
        <= p_b1.max_subclauses_per_sent
        <= p_b2.max_subclauses_per_sent
    )
    assert p_b1.max_smixut_per_sent < p_b2.max_smixut_per_sent
    assert p_c1.max_subclauses_per_sent is None

    train_profs = training_filter_profiles()
    assert train_profs["b1"].forbid_literary_register is True
    assert train_profs["b1"].max_subclauses_per_sent == 2
    assert circumlocution_profile(level="a1").max_subclauses_per_sent is None
    assert (
        circumlocution_profile(level="a1", strict_syntax=True).max_subclauses_per_sent
        == 2
    )
