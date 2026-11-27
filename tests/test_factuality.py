"""Tests for Tier 0 Hebrew structural factuality, Tier 1 NLI hooks, and UD parsing."""

import json

from hebsimp.analyzer import sentence_from_raw
from hebsimp.config import DOCS_DIR
from hebsimp.factuality import inspect_structure
from hebsimp.nli import (
    NLIScore,
    check_nli_forward,
    fix_uninitialized_rope_buffers,
    resolve_nli_label_indices,
)
from hebsimp.records import AnalyzedSentence, FailureReason, Token
from hebsimp.validator import check_pair, profile_by_name


def _tok(
    surface: str,
    lemma: str,
    pos: str,
    *,
    prefixes: tuple[str, ...] = (),
    dep_func: str = "",
    dep_head_idx: int = -1,
) -> Token:
    return Token(
        surface=surface,
        lemma=lemma,
        pos=pos,
        is_proper_noun=(pos == "PROPN"),
        features={},
        prefixes=prefixes,
        dep_func=dep_func,
        dep_head_idx=dep_head_idx,
    )


def test_analyzer_extracts_syntax_and_ner_from_raw_example() -> None:
    raw = json.loads((DOCS_DIR / "analyzer_raw_example.json").read_text("utf-8"))
    sent = sentence_from_raw(raw[0])
    assert sent.tokens[0].dep_func == "nsubj"
    assert sent.tokens[0].dep_head_idx == 1
    assert sent.tokens[3].dep_func == "compound:smixut"
    sent2 = sentence_from_raw(raw[1])
    assert len(sent2.ner_entities) >= 1


def test_tier0_catches_attribution_drop_and_counter_factive_denial() -> None:
    src = AnalyzedSentence(
        "האופוזיציה האשימה את הממשלה כי היא מחלישה את מערכת המשפט.",
        [
            _tok("האופוזיציה", "אופוזיציה", "NOUN", prefixes=("DET",)),
            _tok("האשימה", "מאשים", "VERB"),
            _tok("הממשלה", "ממשלה", "NOUN", prefixes=("DET",)),
            _tok("מחלישה", "מחליש", "VERB"),
        ],
    )
    bad = AnalyzedSentence(
        "הממשלה מחלישה את מערכת המשפט.",
        [
            _tok("הממשלה", "ממשלה", "NOUN", prefixes=("DET",)),
            _tok("מחלישה", "מחליש", "VERB"),
        ],
    )
    alerts = inspect_structure(src, bad)
    assert any(
        a.reason == FailureReason.ATTRIBUTION_ERROR and a.hard_reject for a in alerts
    )

    # Paraphrasing attribution ("לפי האופוזיציה...") must NOT be rejected.
    good = AnalyzedSentence(
        "לפי האופוזיציה, הממשלה מחלישה את המערכת.",
        [
            _tok("לפי", "לפי", "ADP"),
            _tok("האופוזיציה", "אופוזיציה", "NOUN", prefixes=("DET",)),
            _tok("הממשלה", "ממשלה", "NOUN", prefixes=("DET",)),
            _tok("מחלישה", "מחליש", "VERB"),
        ],
    )
    assert not any(
        a.reason == FailureReason.ATTRIBUTION_ERROR
        for a in inspect_structure(src, good)
    )

    # Counter-factive denial -> affirmative claim rejected; denial -> "not" allowed.
    deny_src = AnalyzedSentence(
        "השר הכחיש שהתוכנית תאושר.",
        [
            _tok("השר", "שר", "NOUN"),
            _tok("הכחיש", "הכחיש", "VERB"),
            _tok("תאושר", "אושר", "VERB"),
        ],
    )
    deny_bad = AnalyzedSentence(
        "התוכנית תאושר.",
        [_tok("התוכנית", "תוכנית", "NOUN"), _tok("תאושר", "אושר", "VERB")],
    )
    assert any(
        a.reason == FailureReason.ATTRIBUTION_ERROR
        for a in inspect_structure(deny_src, deny_bad)
    )
    deny_good = AnalyzedSentence(
        "השר אמר שהתוכנית לא תאושר.",
        [
            _tok("השר", "שר", "NOUN"),
            _tok("אמר", "אמר", "VERB"),
            _tok("לא", "לא", "ADV"),
            _tok("תאושר", "אושר", "VERB"),
        ],
    )
    assert not any(a.hard_reject for a in inspect_structure(deny_src, deny_good))


def test_tier0_operators_and_ud_roles() -> None:
    # Negation dropped
    neg_src = AnalyzedSentence(
        "הממשלה לא תבטל את החוק.",
        [_tok("לא", "לא", "ADV"), _tok("תבטל", "ביטל", "VERB")],
    )
    neg_bad = AnalyzedSentence("הממשלה תבטל את החוק.", [_tok("תבטל", "ביטל", "VERB")])
    assert any(
        a.reason == FailureReason.NEGATION_MISMATCH and a.hard_reject
        for a in inspect_structure(neg_src, neg_bad)
    )

    # Conditional dropped
    cond_src = AnalyzedSentence(
        "אם ההצעה תעבור, התקציב יגדל.",
        [_tok("אם", "אם", "SCONJ"), _tok("יגדל", "גדל", "VERB")],
    )
    cond_bad = AnalyzedSentence("התקציב יגדל.", [_tok("יגדל", "גדל", "VERB")])
    assert any(
        a.reason == FailureReason.CAUSAL_OR_CONDITIONAL_ERROR and a.hard_reject
        for a in inspect_structure(cond_src, cond_bad)
    )

    # Modal escalated
    mod_src = AnalyzedSentence("המהלך עלול להזיק למשק.", [_tok("עלול", "עלול", "ADJ")])
    mod_bad = AnalyzedSentence("המהלך חייב להזיק למשק.", [_tok("חייב", "חייב", "ADJ")])
    assert any(
        a.reason == FailureReason.MODALITY_CHANGED and a.hard_reject
        for a in inspect_structure(mod_src, mod_bad)
    )

    # Quantifier flip (some -> all)
    q_src = AnalyzedSentence("חלק מהשרים הצביעו בעד.", [_tok("חלק", "חלק", "NOUN")])
    q_bad = AnalyzedSentence("כל השרים הצביעו בעד.", [_tok("כל", "כל", "DET")])
    assert any(
        a.reason == FailureReason.QUANTIFIER_CHANGED and a.hard_reject
        for a in inspect_structure(q_src, q_bad)
    )

    # Temporal / comparative flip
    t_src = AnalyzedSentence("החוק אושר לפני הבחירות.", [_tok("לפני", "לפני", "ADP")])
    t_bad = AnalyzedSentence("החוק אושר אחרי הבחירות.", [_tok("אחרי", "אחרי", "ADP")])
    assert any(
        a.reason == FailureReason.TEMPORAL_OR_COMPARATIVE_ERROR
        for a in inspect_structure(t_src, t_bad)
    )

    c_src = AnalyzedSentence(
        "המחיר גבוה יותר.", [_tok("גבוה", "גבוה", "ADJ"), _tok("יותר", "יותר", "ADV")]
    )
    c_bad = AnalyzedSentence(
        "המחיר נמוך יותר.", [_tok("נמוך", "נמוך", "ADJ"), _tok("יותר", "יותר", "ADV")]
    )
    assert any(
        a.reason == FailureReason.TEMPORAL_OR_COMPARATIVE_ERROR
        for a in inspect_structure(c_src, c_bad)
    )

    # UD subject/object swap + passive exemption
    r_src = AnalyzedSentence(
        "דני תקף את יוסי.",
        [
            _tok("דני", "דני", "PROPN", dep_func="nsubj", dep_head_idx=1),
            _tok("תקף", "התקיף", "VERB", dep_func="root", dep_head_idx=-1),
            _tok("יוסי", "יוסי", "PROPN", dep_func="obj", dep_head_idx=1),
        ],
    )
    r_bad = AnalyzedSentence(
        "יוסי תקף את דני.",
        [
            _tok("יוסי", "יוסי", "PROPN", dep_func="nsubj", dep_head_idx=1),
            _tok("תקף", "התקיף", "VERB", dep_func="root", dep_head_idx=-1),
            _tok("דני", "דני", "PROPN", dep_func="obj", dep_head_idx=1),
        ],
    )
    assert any(
        a.reason == FailureReason.ROLE_SWAPPED and a.hard_reject
        for a in inspect_structure(r_src, r_bad)
    )


def test_check_pair_nli_escalation_and_prev_context_resolution() -> None:
    # Causal drop triggers soft alert -> NLI catches contradiction / unsupported claim.
    src = AnalyzedSentence(
        "הוא עזב בגלל התקציב.",
        [
            _tok("הוא", "הוא", "PRON"),
            _tok("עזב", "עזב", "VERB"),
            _tok("בגלל", "בגלל", "ADP"),
            _tok("התקציב", "תקציב", "NOUN"),
        ],
    )
    out = AnalyzedSentence(
        "דני עזב והתקציב עלה.",
        [
            _tok("דני", "דני", "PROPN"),
            _tok("עזב", "עזב", "VERB"),
            _tok("התקציב", "תקציב", "NOUN"),
            _tok("עלה", "עלה", "VERB"),
        ],
    )
    seen_premises: list[str] = []

    def fake_nli(pairs: list[tuple[str, str]]) -> list[NLIScore]:
        seen_premises.extend(p for p, _ in pairs)
        return [
            NLIScore(entailment=0.10, neutral=0.15, contradiction=0.75) for _ in pairs
        ]

    res = check_pair(
        src,
        out,
        similarity=0.88,
        profile=profile_by_name("b2"),
        prev_context="דני הגיע לישיבה.",
        nli_function=fake_nli,
        run_nli="on_alert",
    )
    assert res.passed is False
    assert any(f.reason == FailureReason.NLI_CONTRADICTION for f in res.failures)
    assert seen_premises and "דני הגיע לישיבה." in seen_premises[0]
    assert resolve_nli_label_indices(
        {"0": "CONTRADICTION", "1": "NEUTRAL", "2": "ENTAILMENT"}
    ) == (2, 1, 0)
    assert resolve_nli_label_indices({"0": "היסק", "1": "סתירה", "2": "ניטרלי"}) == (
        0,
        2,
        1,
    )

    import types

    import torch

    fake_inner = types.SimpleNamespace(
        freqs_cos=torch.full((8, 4), float("nan")),
        freqs_sin=torch.full((8, 4), float("nan")),
        config=types.SimpleNamespace(hidden_size=16, num_attention_heads=2),
    )
    fake_model = types.SimpleNamespace(model=fake_inner, config=fake_inner.config)
    fix_uninitialized_rope_buffers(fake_model, "cpu")
    assert not torch.isnan(fake_inner.freqs_cos).any()
    assert not torch.isnan(fake_inner.freqs_sin).any()


def test_kalpei_not_matched_as_attribution_and_whole_nli_anaphora() -> None:
    # "כלפי" means "towards" (prefix כ + לפי), not attribution "לפי" (according to).
    src = AnalyzedSentence(
        "ביקורת לגיטימית כלפי עשירים.",
        [
            _tok("ביקורת", "ביקורת", "NOUN"),
            _tok("לגיטימית", "לגיטימי", "ADJ"),
            _tok("כלפי", "כלפי", "ADP"),
            _tok("עשירים", "עשיר", "NOUN"),
        ],
    )
    out = AnalyzedSentence(
        "ביקורת נכונה על אנשים עשירים.",
        [
            _tok("ביקורת", "ביקורת", "NOUN"),
            _tok("נכונה", "נכון", "ADJ"),
            _tok("על", "על", "ADP"),
            _tok("אנשים", "אדם", "NOUN"),
            _tok("עשירים", "עשיר", "NOUN"),
        ],
    )
    assert not any(
        a.reason == FailureReason.ATTRIBUTION_ERROR for a in inspect_structure(src, out)
    )

    # Multi-sentence output is checked as one coherent hypothesis to keep anaphora.
    seen_hypotheses: list[str] = []

    def coherent_nli(pairs: list[tuple[str, str]]) -> list[NLIScore]:
        seen_hypotheses.extend(h for _, h in pairs)
        return [NLIScore(entailment=0.92, neutral=0.06, contradiction=0.02)] * len(
            pairs
        )

    assert (
        check_nli_forward(
            "נפתח תיק חקירה.",
            "פתחו תיק. זה קרה בגלל תלונה.",
            coherent_nli,
        )
        is None
    )
    assert seen_hypotheses == ["פתחו תיק. זה קרה בגלל תלונה."]
