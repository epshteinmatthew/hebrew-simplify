"""Fast unit tests for UD syntactic complexity metrics and validation."""

from __future__ import annotations

from hebsimp.records import AnalyzedSentence, FailureReason, Token
from hebsimp.simplifier import simplicity_rank_key
from hebsimp.syntax import measure_syntax, split_analyzed_sentences
from hebsimp.validator import (
    ValidationProfile,
    check_syntax_complexity,
    needs_simplifying,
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
