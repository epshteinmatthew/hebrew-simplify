"""Tier 0 zero-cost Hebrew structural & semantic-operator factuality checks.

Inspects morph + prefix + Universal Dependencies (`dep_func`, `dep_head_idx`)
already produced by `dicta-il/dictabert-joint` to detect semantic corruption:
1. Attribution drops / counter-factive flips
2. Negation mismatches & privative nominal drops (`ביטול`, `היעדר`, `חוסר`)
3. Epistemic / deontic modality escalation
4. Disjoint quantifier bucket shifts
5. Causal vs conjunctive drift & conditional drops (`אם`, `אלמלא`, `בתנאי`)
6. Temporal inversions (`לפני` <-> `אחרי`) & comparative polarity flips
7. Agent / patient UD role swaps (`nsubj` <-> `obj`/`obl`)
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from hebsimp.hebrew_text import fold_for_matching
from hebsimp.records import AnalyzedSentence, FailureReason, Token

HEBREW_PREFIX_LETTERS = frozenset("הבולמשכ")

# Matrix reporting / stance verbs grouped by embedded-clause factivity.
NON_FACTIVE_ATTRIBUTION_LEMMAS = frozenset(
    {
        "טען",
        "אמר",
        "האשים",
        "מאשים",
        "דיווח",
        "מסר",
        "העריך",
        "מעריך",
        "סבר",
        "סבור",
        "חושב",
        "חשב",
        "ציין",
        "הוסיף",
        "הזהיר",
        "חשד",
        "איים",
        "דרש",
        "ביקש",
        "הציע",
        "הצהיר",
        "הסביר",
        "סיפר",
        "פרסם",
        "קרא",
        "שאל",
        "השיב",
        "ענה",
        "הביע",
        "רמז",
    }
)
NEGATIVE_FACTIVE_ATTRIBUTION_LEMMAS = frozenset(
    {"הכחיש", "מכחיש", "שלל", "סירב", "דחה", "סתר", "הפריך"}
)
FACTIVE_ATTRIBUTION_LEMMAS = frozenset({"הודה", "אישר", "מאשר", "הוכיח", "חשף", "מצא"})
ALL_ATTRIBUTION_LEMMAS = (
    NON_FACTIVE_ATTRIBUTION_LEMMAS
    | NEGATIVE_FACTIVE_ATTRIBUTION_LEMMAS
    | FACTIVE_ATTRIBUTION_LEMMAS
)

EVIDENTIAL_MARKERS = (
    "לטענת",
    "לדברי",
    "לפי",
    "על פי",
    "בהתאם ל",
    "לכאורה",
    "כביכול",
    "ככל הנראה",
    "מבחינת",
)

NEGATION_LEMMAS = frozenset({"לא", "איננו", "אין", "אל", "טרם", "ללא", "בלי", "שום"})
NEGATION_SURFACES = frozenset(
    {
        "לא",
        "אינו",
        "אינה",
        "אינם",
        "אינן",
        "איננו",
        "אין",
        "אל",
        "טרם",
        "ללא",
        "בלי",
        "מבלי",
        "בלתי",
        "שום",
        "אף",
    }
)
PRIVATIVE_NOUN_LEMMAS = frozenset(
    {
        "ביטול",
        "היעדר",
        "חוסר",
        "מחסור",
        "סירוב",
        "הכחשה",
        "כישלון",
        "דחייה",
        "איסור",
        "מניעה",
    }
)

WEAK_MODALS = frozenset(
    {"עשוי", "עלול", "יכול", "אפשר", "ייתכן", "סביר", "מסתבר", "ככל הנראה", "כנראה"}
)
STRONG_MODALS = frozenset({"חייב", "מוכרח", "זקוק", "מוטל", "וודאי", "בטוח"})
DEONTIC_PLANNED_MODALS = frozenset({"אמור", "מתוכנן", "צפוי"})

CONDITIONAL_MARKERS = frozenset({"אם", "לו", "אילולא", "אלמלא", "אלא אם"})
CONDITIONAL_PHRASES = ("בתנאי ש", "במקרה ש", "אלא אם", "כל עוד")

CAUSAL_MARKERS = frozenset(
    {"בגלל", "מכיוון", "מאחר", "משום", "בשל", "עקב", "לכן", "לאור"}
)
CAUSAL_PHRASES = ("בגלל ש", "מכיוון ש", "מאחר ש", "משום ש", "כתוצאה מ", "גרם ל")

QUANTIFIER_BUCKETS: dict[str, frozenset[str]] = {
    "all": frozenset({"כל", "כולם", "כולן", "לגמרי", "תמיד"}),
    "most": frozenset({"רוב", "רובו", "רובה", "רובם", "בעיקר"}),
    "some": frozenset({"חלק", "קצת", "מעט", "כמה", "מיעוט", "לפעמים"}),
    "none": frozenset({"כלום", "אף אחד", "אף לא", "לעולם לא"}),
}
APPROX_MODIFIERS = frozenset({"בערך", "כמעט", "סביב", "קרוב ל", "לפחות", "לכל היותר"})

TEMPORAL_OPPOSITES: tuple[tuple[str, str], ...] = (
    ("לפני", "אחרי"),
    ("לפני", "לאחר"),
    ("טרם", "אחרי"),
    ("טרם", "לאחר"),
)
COMPARATIVE_OPPOSITES: tuple[tuple[str, str], ...] = (
    ("יותר", "פחות"),
    ("גדול", "קטן"),
    ("גבוה", "נמוך"),
    ("יקר", "זול"),
    ("חזק", "חלש"),
    ("מהיר", "איטי"),
    ("עלייה", "ירידה"),
    ("עלה", "ירד"),
)


@dataclass(frozen=True)
class StructuralAlert:
    """One Tier 0 structural or operator mismatch signal."""

    category: str
    reason: FailureReason
    detail: str
    hard_reject: bool = False


def _clean_word(token: Token) -> str:
    return fold_for_matching(token.surface).strip(".,:;!?\"'()-–—־ ")


def _stem_with_prefixes(token: Token) -> str:
    word = _clean_word(token)
    if token.prefixes and len(word) > len(token.prefixes):
        # Strip only as many prefix chars as dictabert-joint segmented.
        strip_n = 0
        for ch in word[: len(token.prefixes)]:
            if ch in HEBREW_PREFIX_LETTERS:
                strip_n += 1
            else:
                break
        if strip_n and len(word) - strip_n >= 2:
            return word[strip_n:]
    return word


def _normalized_forms(token: Token) -> set[str]:
    forms = {_clean_word(token), _stem_with_prefixes(token)}
    if token.lemma:
        forms.add(fold_for_matching(token.lemma))
    return {f for f in forms if f}


def _normalized_text(sentence: AnalyzedSentence) -> str:
    return fold_for_matching(sentence.text)


def _has_syntax(sentence: AnalyzedSentence) -> bool:
    return any(bool(t.dep_func) for t in sentence.tokens)


def _extract_attribution(sentence: AnalyzedSentence) -> tuple[set[str], set[str]]:
    """Return (attribution_classes, lexical_markers) found in sentence."""
    classes: set[str] = set()
    markers: set[str] = set()
    text_norm = _normalized_text(sentence)
    for phrase in EVIDENTIAL_MARKERS:
        # Exclude prefix `כ` (`כלפי` = "towards") and require a right word boundary.
        if re.search(
            rf"(?:^|[\s\"'שולבמ]){re.escape(phrase)}(?=$|[\s.,:;!?\"'()-])",
            text_norm,
        ):
            classes.add("evidential")
            markers.add(phrase)

    for token in sentence.tokens:
        forms = _normalized_forms(token)
        # Only match actual verbs to avoid noun collisions (e.g. מסר "message").
        if token.pos == "VERB":
            if forms & NEGATIVE_FACTIVE_ATTRIBUTION_LEMMAS:
                classes.add("negative_factive")
                markers.update(forms & NEGATIVE_FACTIVE_ATTRIBUTION_LEMMAS)
            elif forms & NON_FACTIVE_ATTRIBUTION_LEMMAS:
                classes.add("non_factive")
                markers.update(forms & NON_FACTIVE_ATTRIBUTION_LEMMAS)
            elif forms & FACTIVE_ATTRIBUTION_LEMMAS:
                classes.add("factive")
                markers.update(forms & FACTIVE_ATTRIBUTION_LEMMAS)
    return classes, markers


def _negation_count(sentence: AnalyzedSentence) -> tuple[int, int]:
    """Return (explicit_neg_tokens, privative_noun_tokens)."""
    explicit = 0
    privative = 0
    text_norm = _normalized_text(sentence)
    tokens = sentence.tokens
    for idx, token in enumerate(tokens):
        forms = _normalized_forms(token)
        stem = _stem_with_prefixes(token)
        if stem == "בלתי":
            next_word = _clean_word(tokens[idx + 1]) if idx + 1 < len(tokens) else ""
            if next_word in {"נפרד", "נפרדת", "נפרדים", "רגיל", "רגילה", "תלוי"}:
                continue
            privative += 1
        elif (
            token.pos in ("ADV", "AUX", "VERB")
            and ((forms & NEGATION_LEMMAS) or stem in NEGATION_SURFACES)
        ) or stem in {"ללא", "בלי", "מבלי"}:
            explicit += 1
        elif (forms & PRIVATIVE_NOUN_LEMMAS) or stem.startswith("אי-"):
            privative += 1
    if "בלתי נמנע" in text_norm and explicit > 0:
        explicit = max(0, explicit - 1)
    return explicit, privative


def check_attribution(
    source: AnalyzedSentence, output: AnalyzedSentence
) -> StructuralAlert | None:
    """Detect dropped attribution wrappers or flipped counter-factive verbs."""
    src_classes, src_markers = _extract_attribution(source)
    if not src_classes:
        return None
    out_classes, _ = _extract_attribution(output)
    if "negative_factive" in src_classes and "negative_factive" not in out_classes:
        src_neg, src_priv = _negation_count(source)
        out_neg, out_priv = _negation_count(output)
        # Converting "denied X" -> "said not X" / "not X" preserves polarity.
        if (out_neg + out_priv) <= (src_neg + src_priv):
            return StructuralAlert(
                category="attribution",
                reason=FailureReason.ATTRIBUTION_ERROR,
                detail=(
                    f"negative-factive attribution dropped without negation: "
                    f"{', '.join(sorted(src_markers))}"
                ),
                hard_reject=True,
            )
    if (
        "non_factive" in src_classes or "evidential" in src_classes
    ) and not out_classes:
        return StructuralAlert(
            category="attribution",
            reason=FailureReason.ATTRIBUTION_ERROR,
            detail=(
                f"attributed claim converted to bare fact (missing "
                f"{', '.join(sorted(src_markers))})"
            ),
            hard_reject=True,
        )
    return None


def check_negation(
    source: AnalyzedSentence, output: AnalyzedSentence
) -> StructuralAlert | None:
    """Detect flipped explicit negation or dropped privative nominals."""
    src_neg, src_priv = _negation_count(source)
    out_neg, out_priv = _negation_count(output)
    src_classes, _ = _extract_attribution(source)
    out_classes, _ = _extract_attribution(output)

    # Allow replacing negative-factive verb with explicit negation ("denied"->"not").
    if "negative_factive" in src_classes and "negative_factive" not in out_classes:
        return None

    if src_neg > 0 and out_neg == 0 and out_priv == 0:
        return StructuralAlert(
            category="negation",
            reason=FailureReason.NEGATION_MISMATCH,
            detail="source explicit negation disappeared in output",
            hard_reject=True,
        )
    if src_priv > 0 and out_neg == 0 and out_priv == 0:
        return StructuralAlert(
            category="negation",
            reason=FailureReason.NEGATION_MISMATCH,
            detail="source privative nominal dropped without negative expression",
            hard_reject=False,
        )
    if (
        src_neg == 0
        and src_priv == 0
        and out_neg > 0
        and "negative_factive" not in src_classes
    ):
        return StructuralAlert(
            category="negation",
            reason=FailureReason.NEGATION_MISMATCH,
            detail="output introduced negation absent in source",
            hard_reject=False,
        )
    return None


def _extract_conditionals(sentence: AnalyzedSentence) -> set[str]:
    found: set[str] = set()
    text_norm = _normalized_text(sentence)
    for phrase in CONDITIONAL_PHRASES:
        if phrase in text_norm:
            found.add(phrase)
    tokens = sentence.tokens
    for idx, token in enumerate(tokens):
        stem = _stem_with_prefixes(token)
        if stem == "אם":
            prev_stem = _stem_with_prefixes(tokens[idx - 1]) if idx > 0 else ""
            if prev_stem in {"בין", "אלא"}:
                continue
        if stem in CONDITIONAL_MARKERS and (
            not _has_syntax(sentence)
            or token.dep_func in ("mark", "advmod", "case", "")
        ):
            found.add(stem)
    return found


def _extract_causals(sentence: AnalyzedSentence) -> set[str]:
    found: set[str] = set()
    text_norm = _normalized_text(sentence)
    for phrase in CAUSAL_PHRASES:
        if phrase in text_norm:
            found.add(phrase)
    for token in sentence.tokens:
        stem = _stem_with_prefixes(token)
        if stem in CAUSAL_MARKERS:
            found.add(stem)
    return found


def check_conditional_and_causal(
    source: AnalyzedSentence, output: AnalyzedSentence
) -> list[StructuralAlert]:
    """Detect dropped conditional wrappers and missing causal connectives."""
    alerts: list[StructuralAlert] = []
    src_cond = _extract_conditionals(source)
    out_cond = _extract_conditionals(output)
    if src_cond and not out_cond:
        alerts.append(
            StructuralAlert(
                category="conditionality",
                reason=FailureReason.CAUSAL_OR_CONDITIONAL_ERROR,
                detail=f"conditional marker dropped ({', '.join(sorted(src_cond))})",
                hard_reject=True,
            )
        )
    src_cause = _extract_causals(source)
    out_cause = _extract_causals(output)
    if src_cause and not out_cause:
        detail = ", ".join(sorted(src_cause))
        alerts.append(
            StructuralAlert(
                category="causality",
                reason=FailureReason.CAUSAL_OR_CONDITIONAL_ERROR,
                detail=f"causal connective changed or dropped ({detail})",
                hard_reject=False,
            )
        )
    elif not src_cause and out_cause:
        detail = ", ".join(sorted(out_cause))
        alerts.append(
            StructuralAlert(
                category="causality",
                reason=FailureReason.CAUSAL_OR_CONDITIONAL_ERROR,
                detail=f"output introduced causal claim ({detail})",
                hard_reject=False,
            )
        )
    return alerts


def _modal_strength(sentence: AnalyzedSentence) -> tuple[bool, bool, bool]:
    """Return (has_weak_epistemic, has_strong_deontic, has_planned)."""
    weak = strong = planned = False
    text_norm = _normalized_text(sentence)
    if "ייתכן" in text_norm or "ככל הנראה" in text_norm:
        weak = True
    for token in sentence.tokens:
        forms = _normalized_forms(token)
        if forms & WEAK_MODALS:
            weak = True
        if forms & STRONG_MODALS:
            strong = True
        if forms & DEONTIC_PLANNED_MODALS:
            planned = True
    return weak, strong, planned


def check_modality(
    source: AnalyzedSentence, output: AnalyzedSentence
) -> StructuralAlert | None:
    """Detect hedged uncertainty upgraded to certainty or weak↔strong flips."""
    s_weak, s_strong, s_plan = _modal_strength(source)
    o_weak, o_strong, o_plan = _modal_strength(output)
    if s_weak and not o_weak and not o_plan:
        return StructuralAlert(
            category="modality",
            reason=FailureReason.MODALITY_CHANGED,
            detail="hedged possibility upgraded to categorical or deontic claim",
            hard_reject=o_strong,
        )
    if s_plan and not o_plan and not o_weak:
        return StructuralAlert(
            category="modality",
            reason=FailureReason.MODALITY_CHANGED,
            detail="planned/expected modal dropped",
            hard_reject=False,
        )
    if not s_strong and o_strong and s_weak:
        return StructuralAlert(
            category="modality",
            reason=FailureReason.MODALITY_CHANGED,
            detail="weak modal turned into obligation/certainty",
            hard_reject=True,
        )
    return None


def _quantifier_buckets(sentence: AnalyzedSentence) -> set[str]:
    found: set[str] = set()
    text_norm = _normalized_text(sentence)
    for bucket, words in QUANTIFIER_BUCKETS.items():
        for w in words:
            if " " in w and w in text_norm:
                found.add(bucket)
    for token in sentence.tokens:
        forms = _normalized_forms(token)
        for bucket, words in QUANTIFIER_BUCKETS.items():
            if forms & words:
                found.add(bucket)
    return found


def check_quantifiers(
    source: AnalyzedSentence, output: AnalyzedSentence
) -> StructuralAlert | None:
    """Detect shifts across disjoint quantifier scopes (some <-> all/none)."""
    s_q = _quantifier_buckets(source)
    o_q = _quantifier_buckets(output)
    dropped = s_q - o_q
    added = o_q - s_q
    if (
        ("some" in dropped and ("all" in added or "none" in added))
        or ("all" in dropped and ("none" in added or "some" in added))
        or (
            "none" in dropped and ("all" in added or "most" in added or "some" in added)
        )
    ):
        return StructuralAlert(
            category="quantification",
            reason=FailureReason.QUANTIFIER_CHANGED,
            detail=f"quantifier bucket shifted {sorted(s_q)} -> {sorted(o_q)}",
            hard_reject=True,
        )
    # Dropping numeric hedge like "בערך" or "לפחות" turns approximate into exact.
    if any(
        any(ch.isdigit() for ch in t.surface) or t.pos == "NUM" for t in source.tokens
    ):
        s_text = _normalized_text(source)
        o_text = _normalized_text(output)
        s_approx = {
            m for m in APPROX_MODIFIERS if re.search(rf"\b{re.escape(m)}", s_text)
        }
        if s_approx and not any(m in o_text for m in APPROX_MODIFIERS):
            return StructuralAlert(
                category="quantification",
                reason=FailureReason.QUANTIFIER_CHANGED,
                detail=f"numeric qualifier dropped ({', '.join(sorted(s_approx))})",
                hard_reject=False,
            )
    return None


BEFORE_MARKERS = frozenset({"לפני", "טרם"})
AFTER_MARKERS = frozenset({"אחרי", "לאחר"})


def check_temporal_and_comparative(
    source: AnalyzedSentence, output: AnalyzedSentence
) -> StructuralAlert | None:
    """Detect inverted before/after markers and flipped comparative adjectives."""
    s_forms = {f for t in source.tokens for f in _normalized_forms(t)}
    o_forms = {f for t in output.tokens for f in _normalized_forms(t)}

    s_before = bool(s_forms & BEFORE_MARKERS)
    s_after = bool(s_forms & AFTER_MARKERS)
    o_before = bool(o_forms & BEFORE_MARKERS)
    o_after = bool(o_forms & AFTER_MARKERS)
    if (s_before and not s_after and o_after and not o_before) or (
        s_after and not s_before and o_before and not o_after
    ):
        return StructuralAlert(
            category="temporal",
            reason=FailureReason.TEMPORAL_OR_COMPARATIVE_ERROR,
            detail="temporal order flipped (before <-> after)",
            hard_reject=True,
        )

    # For "יותר"/"פחות", exclude degree pairs like "פחות" <-> "קטן יותר" (both = less).
    less_adjs = {"קטן", "נמוך", "זול", "חלש", "איטי", "ירידה", "ירד"}
    more_adjs = {"גדול", "גבוה", "יקר", "חזק", "מהיר", "עלייה", "עלה"}
    for a, b in COMPARATIVE_OPPOSITES:
        if (a, b) == ("יותר", "פחות") and (
            (s_forms & less_adjs)
            or (o_forms & less_adjs)
            or (s_forms & more_adjs)
            or (o_forms & more_adjs)
        ):
            continue
        if (
            a in s_forms and b not in s_forms and b in o_forms and a not in o_forms
        ) or (b in s_forms and a not in s_forms and a in o_forms and b not in o_forms):
            return StructuralAlert(
                category="comparison",
                reason=FailureReason.TEMPORAL_OR_COMPARATIVE_ERROR,
                detail=f"comparative polarity flipped ({a} <-> {b})",
                hard_reject=True,
            )
    return None


def _has_passive_by_agent(sentence: AnalyzedSentence) -> bool:
    text_norm = _normalized_text(sentence)
    return "על ידי" in text_norm or "בידי " in text_norm


def _verb_role_frames(
    sentence: AnalyzedSentence,
) -> dict[str, tuple[set[str], set[str]]]:
    """Map verb lemma -> (subject_lemmas, object_lemmas) using UD dependency arcs."""
    frames: dict[str, tuple[set[str], set[str]]] = {}
    if not _has_syntax(sentence) or _has_passive_by_agent(sentence):
        return frames
    for token in sentence.tokens:
        head_idx = token.dep_head_idx
        if head_idx < 0 or head_idx >= len(sentence.tokens):
            continue
        head = sentence.tokens[head_idx]
        if head.pos != "VERB" or not head.lemma:
            continue
        if token.pos not in ("NOUN", "PROPN"):
            continue
        role_lemma = token.lemma or _stem_with_prefixes(token)
        subjs, objs = frames.setdefault(head.lemma, (set(), set()))
        if token.dep_func == "nsubj":
            subjs.add(role_lemma)
        elif token.dep_func in ("obj", "iobj"):
            objs.add(role_lemma)
    return frames


def check_role_swaps(
    source: AnalyzedSentence, output: AnalyzedSentence
) -> StructuralAlert | None:
    """Detect subject/object swaps on shared verbs (Goyal & Durrett DAE insight)."""
    src_frames = _verb_role_frames(source)
    out_frames = _verb_role_frames(output)
    if not src_frames or not out_frames:
        return None
    for verb, (s_subj, s_obj) in src_frames.items():
        if verb not in out_frames:
            continue
        o_subj, o_obj = out_frames[verb]
        if not s_subj or not s_obj or not o_subj or not o_obj:
            continue
        # Only flag active-argument inversion where exact subj and obj swapped sides.
        if (s_subj & o_obj) and (s_obj & o_subj) and not (s_subj & o_subj):
            return StructuralAlert(
                category="entity_relationship",
                reason=FailureReason.ROLE_SWAPPED,
                detail=(
                    f"subject/object swapped on verb '{verb}': "
                    f"{sorted(s_subj)} -> {sorted(o_subj)}"
                ),
                hard_reject=True,
            )
    return None


def inspect_structure(
    source: AnalyzedSentence, output: AnalyzedSentence
) -> list[StructuralAlert]:
    """Run all Tier 0 structural & semantic-operator checks on (source, output)."""
    alerts: list[StructuralAlert] = []
    for alert in (
        check_attribution(source, output),
        check_negation(source, output),
        *check_conditional_and_causal(source, output),
        check_modality(source, output),
        check_quantifiers(source, output),
        check_temporal_and_comparative(source, output),
        check_role_swaps(source, output),
    ):
        if alert is not None:
            alerts.append(alert)
    return alerts
