"""Decide whether a simplification is acceptable, and whether a source needs one.

A simplification passes when it is Hebrew, actually changed, uses only
whitelisted content words (names exempt), has short and few sentences,
keeps every number and name of the source, and keeps its meaning (LaBSE
similarity). Every check runs, so the result lists all failures at once.
Terms are defined in docs/GLOSSARY.md.

Example:
    validate(<complex sentence>, <simple rewrite>)
    ->  ValidationResult(passed=True, failures=[], similarity=0.86)
    validate(<complex sentence>, <rewrite that dropped the year>)
    ->  ValidationResult(passed=False, similarity=0.81, failures=[
            Failure(reason=NUMBER_MISSING, detail="1948")])

The model work (analysis, embeddings) happens in validate_many; the checks
themselves are plain functions of analyzed text, so tests can run them with
a fake analyzer and fixed similarity scores.
"""

import functools
import re
import string
from collections.abc import Callable
from dataclasses import dataclass

from hebsimp.analyzer import analyze
from hebsimp.config import (
    A1_C1_RUNG_NAMES,
    A1_MAX_WORDS,
    A1_WHITELIST_SIZE,
    A2_MAX_WORDS,
    A2_WHITELIST_SIZE,
    B1_MAX_WORDS,
    B1_WHITELIST_SIZE,
    B2_MAX_WORDS,
    B2_WHITELIST_SIZE,
    BEGINNER_MAX_WORDS,
    BEGINNER_WHITELIST_SIZE,
    C1_MAX_WORDS,
    C1_WHITELIST_SIZE,
    CASCADE_RUNG_NAMES,
    INTERMEDIATE_MAX_WORDS,
    LIGHT_MAX_WORDS,
    MAX_LENGTH_RATIO,
    MIN_HEBREW_LETTER_RATIO,
    MIN_SIMILARITY,
    MONTH_NAMES_PATH,
    NEWS_WHITELIST_SIZE,
    SIMILARITY_MODEL,
    SIMILARITY_REVISION,
    SIMPLE_MAX_SENTENCES,
    SIMPLE_MAX_WORDS_PER_SENTENCE,
)
from hebsimp.device import detect_device
from hebsimp.factuality import inspect_structure
from hebsimp.hebrew_text import (
    ONE_LETTER_PREFIXES,
    TERMINAL_PUNCTUATION,
    count_words,
    fold_for_matching,
    hebrew_letter_ratio,
    normalize_for_dedup,
    split_sentences,
)
from hebsimp.nli import NLIFunction, NLIThresholds, check_nli_forward
from hebsimp.records import (
    AnalyzedSentence,
    Failure,
    FailureReason,
    Token,
    ValidationResult,
)
from hebsimp.syntax import measure_syntax
from hebsimp.whitelist import countable_lemma, load_top_whitelist, load_whitelist

# A comma between two digits is a thousands separator: "1,000" -> "1000".
THOUSANDS_COMMA = re.compile(r"(?<=\d),(?=\d)")
DIGIT_RUN = re.compile(r"\d+")

AnalyzeFunction = Callable[[list[str]], list[AnalyzedSentence]]
SimilarityFunction = Callable[[list[str], list[str]], list[float]]

# Third-person subject pronouns that can silently replace a named group/noun.
THIRD_PERSON_SUBJECT_PRONOUNS = frozenset({"הוא", "היא", "הם", "הן"})


@dataclass(frozen=True)
class ValidationProfile:
    """Thresholds and anti-omission rules for validating a simplification."""

    name: str
    whitelist: frozenset[str]
    max_words: int = SIMPLE_MAX_WORDS_PER_SENTENCE
    max_sentences: int = SIMPLE_MAX_SENTENCES
    min_length_ratio: float = 0.0
    max_length_ratio: float = MAX_LENGTH_RATIO
    min_similarity: float = MIN_SIMILARITY
    max_kept_source_nouns: int = 0
    allow_kept_source_lemmas: bool = False
    check_offlist: bool = True
    require_simplification_progress: bool = False
    forbid_new_pronouns: bool = False
    min_noun_retention: float = 0.0
    forbid_tense_shift: bool = False
    enforce_factuality: bool = True
    nli_thresholds: NLIThresholds = NLIThresholds()
    max_subclauses_per_sent: int | None = None
    max_smixut_per_sent: int | None = None
    max_passives_per_sent: int | None = None
    max_bound_clitics_per_sent: int | None = None
    forbid_literary_register: bool = False


def default_profile(whitelist: frozenset[str] | None = None) -> ValidationProfile:
    """Return the standard strict profile matching the dataset filter."""
    return ValidationProfile(
        name="strict",
        whitelist=load_whitelist() if whitelist is None else whitelist,
    )


def profile_by_name(name: str) -> ValidationProfile:
    """Return one of the built-in validation profiles by name (legacy or A1-C1)."""
    key = name.strip().lower()
    if key == "n1":
        key = "c1"
    if key == "strict":
        return default_profile()
    if key == "beginner":
        return ValidationProfile(
            name="beginner",
            whitelist=load_top_whitelist(BEGINNER_WHITELIST_SIZE),
            max_words=BEGINNER_MAX_WORDS,
            min_length_ratio=0.70,
            min_similarity=0.80,
            max_kept_source_nouns=0,
            require_simplification_progress=False,
            forbid_new_pronouns=True,
            min_noun_retention=0.75,
            forbid_tense_shift=True,
        )
    if key == "intermediate":
        return ValidationProfile(
            name="intermediate",
            whitelist=load_top_whitelist(NEWS_WHITELIST_SIZE),
            max_words=INTERMEDIATE_MAX_WORDS,
            min_length_ratio=0.70,
            min_similarity=0.78,
            max_kept_source_nouns=1,
            require_simplification_progress=True,
            forbid_new_pronouns=True,
            min_noun_retention=0.70,
            forbid_tense_shift=True,
        )
    if key == "light":
        return ValidationProfile(
            name="light",
            whitelist=load_top_whitelist(NEWS_WHITELIST_SIZE),
            max_words=LIGHT_MAX_WORDS,
            min_length_ratio=0.70,
            min_similarity=0.78,
            allow_kept_source_lemmas=True,
            require_simplification_progress=False,
            forbid_new_pronouns=True,
            min_noun_retention=0.70,
            forbid_tense_shift=True,
        )
    if key == "a1":
        return ValidationProfile(
            name="a1",
            whitelist=load_top_whitelist(A1_WHITELIST_SIZE),
            max_words=A1_MAX_WORDS,
            max_sentences=5,
            min_length_ratio=0.70,
            max_length_ratio=2.20,
            min_similarity=0.75,
            max_kept_source_nouns=0,
            require_simplification_progress=False,
            forbid_new_pronouns=True,
            min_noun_retention=0.0,
            forbid_tense_shift=True,
            max_subclauses_per_sent=1,
            max_smixut_per_sent=2,
            max_passives_per_sent=0,
            max_bound_clitics_per_sent=0,
            forbid_literary_register=True,
        )
    if key == "a2":
        return ValidationProfile(
            name="a2",
            whitelist=load_top_whitelist(A2_WHITELIST_SIZE),
            max_words=A2_MAX_WORDS,
            max_sentences=4,
            min_length_ratio=0.70,
            max_length_ratio=1.90,
            min_similarity=0.77,
            max_kept_source_nouns=1,
            require_simplification_progress=False,
            forbid_new_pronouns=True,
            min_noun_retention=0.0,
            forbid_tense_shift=True,
            max_subclauses_per_sent=2,
            max_smixut_per_sent=3,
            max_passives_per_sent=1,
            max_bound_clitics_per_sent=1,
            forbid_literary_register=True,
        )
    if key == "b1":
        return ValidationProfile(
            name="b1",
            whitelist=load_top_whitelist(B1_WHITELIST_SIZE),
            max_words=B1_MAX_WORDS,
            min_length_ratio=0.70,
            max_length_ratio=1.40,
            min_similarity=0.78,
            max_kept_source_nouns=2,
            require_simplification_progress=True,
            forbid_new_pronouns=True,
            min_noun_retention=0.60,
            forbid_tense_shift=True,
            max_subclauses_per_sent=3,
            max_smixut_per_sent=3,
        )
    if key == "b2":
        return ValidationProfile(
            name="b2",
            whitelist=load_top_whitelist(B2_WHITELIST_SIZE),
            max_words=B2_MAX_WORDS,
            min_length_ratio=0.75,
            min_similarity=0.80,
            allow_kept_source_lemmas=True,
            require_simplification_progress=False,
            forbid_new_pronouns=True,
            min_noun_retention=0.70,
            forbid_tense_shift=True,
            max_subclauses_per_sent=3,
            max_smixut_per_sent=4,
        )
    if key == "c1":
        return ValidationProfile(
            name="c1",
            whitelist=load_top_whitelist(C1_WHITELIST_SIZE),
            max_words=C1_MAX_WORDS,
            min_length_ratio=0.80,
            min_similarity=0.85,
            allow_kept_source_lemmas=True,
            check_offlist=False,
            require_simplification_progress=False,
            forbid_new_pronouns=True,
            min_noun_retention=0.75,
            forbid_tense_shift=True,
        )
    raise ValueError(
        f"Unknown validation profile {name!r}; expected strict, "
        "beginner/intermediate/light, or a1/a2/b1/b2/c1."
    )


def cascade_profiles() -> tuple[ValidationProfile, ...]:
    """Return the ordered learner rungs from strictest to lightest."""
    return tuple(profile_by_name(name) for name in CASCADE_RUNG_NAMES)


def profiles_for_level(level: str) -> tuple[ValidationProfile, ...]:
    """Return the cascade of profiles starting at the user's chosen level."""
    key = level.strip().lower()
    if key == "n1":
        key = "c1"
    if key in A1_C1_RUNG_NAMES:
        start = A1_C1_RUNG_NAMES.index(key)
        return tuple(profile_by_name(name) for name in A1_C1_RUNG_NAMES[start:])
    order = tuple(CASCADE_RUNG_NAMES)
    if key in order:
        start = order.index(key)
        return tuple(profile_by_name(name) for name in order[start:])
    if key == "strict":
        return (default_profile(),)
    raise ValueError(
        f"Unknown starting level {level!r}; "
        "expected a1/a2/b1/b2/c1 or beginner/intermediate/light."
    )


def circumlocution_profile(
    whitelist: frozenset[str] | None = None,
    level: str | None = None,
    strict_syntax: bool = False,
) -> ValidationProfile:
    """Validation profile for Stage 1 circumlocution (keeps names/numbers/tense)."""
    active = load_whitelist() if whitelist is None else whitelist
    lv = (level or "").strip().lower()
    if lv == "n1":
        lv = "c1"
    if lv in ("b1", "intermediate"):
        return ValidationProfile(
            name="circumlocution_b1",
            whitelist=active,
            max_words=35,
            max_sentences=4,
            min_length_ratio=0.70,
            max_length_ratio=1.60,
            min_similarity=0.78,
            allow_kept_source_lemmas=True,
            check_offlist=False,
            require_simplification_progress=False,
            forbid_new_pronouns=True,
            min_noun_retention=0.40,
            forbid_tense_shift=True,
            max_subclauses_per_sent=2 if strict_syntax else None,
            max_smixut_per_sent=3 if strict_syntax else None,
            forbid_literary_register=strict_syntax,
        )
    if lv in ("b2", "light"):
        return ValidationProfile(
            name="circumlocution_b2",
            whitelist=active,
            max_words=38,
            max_sentences=3,
            min_length_ratio=0.75,
            max_length_ratio=1.45,
            min_similarity=0.80,
            allow_kept_source_lemmas=True,
            check_offlist=False,
            require_simplification_progress=False,
            forbid_new_pronouns=True,
            min_noun_retention=0.55,
            forbid_tense_shift=True,
            max_subclauses_per_sent=3 if strict_syntax else None,
            max_smixut_per_sent=4 if strict_syntax else None,
        )
    if lv == "c1":
        return ValidationProfile(
            name="circumlocution_c1",
            whitelist=active,
            max_words=42,
            max_sentences=3,
            min_length_ratio=0.80,
            max_length_ratio=1.35,
            min_similarity=0.84,
            allow_kept_source_lemmas=True,
            check_offlist=False,
            require_simplification_progress=False,
            forbid_new_pronouns=True,
            min_noun_retention=0.70,
            forbid_tense_shift=True,
        )
    max_ratio = 2.00 if lv == "a2" else 2.20
    is_a1 = lv in ("a1", "beginner")
    is_a2 = lv == "a2"
    return ValidationProfile(
        name=f"circumlocution_{lv}" if lv else "circumlocution",
        whitelist=active,
        max_words=45,
        max_sentences=5,
        min_length_ratio=0.70,
        max_length_ratio=max_ratio,
        min_similarity=0.75,
        allow_kept_source_lemmas=True,
        check_offlist=False,
        require_simplification_progress=False,
        forbid_new_pronouns=False,
        min_noun_retention=0.0,
        forbid_tense_shift=True,
        max_subclauses_per_sent=(2 if (strict_syntax and (is_a1 or is_a2)) else None),
        max_smixut_per_sent=(
            (2 if is_a1 else 3) if (strict_syntax and (is_a1 or is_a2)) else None
        ),
        max_passives_per_sent=(
            (0 if is_a1 else 1) if (strict_syntax and (is_a1 or is_a2)) else None
        ),
        max_bound_clitics_per_sent=(
            (0 if is_a1 else 1) if (strict_syntax and (is_a1 or is_a2)) else None
        ),
        forbid_literary_register=(strict_syntax and (is_a1 or is_a2)),
    )


# --- Shared helpers ----------------------------------------------------------


@functools.cache
def load_month_names() -> frozenset[str]:
    """Return the month names that check_names_kept does not require."""
    if not MONTH_NAMES_PATH.exists():
        raise FileNotFoundError(
            f"{MONTH_NAMES_PATH} not found. It ships with the repository; "
            "restore it with `git checkout -- tests/fixtures`."
        )
    lines = MONTH_NAMES_PATH.read_text(encoding="utf-8").splitlines()
    return frozenset(line.strip() for line in lines if line.strip())


def offlist_lemmas(sentence: AnalyzedSentence, whitelist: frozenset[str]) -> list[str]:
    """Return content lemmas not on the whitelist, in order, without repeats."""
    found = []
    for token in sentence.tokens:
        lemma = countable_lemma(token)
        if lemma is not None and lemma not in whitelist and lemma not in found:
            found.append(lemma)
    return found


def needs_simplifying(
    source: AnalyzedSentence,
    whitelist: frozenset[str] | None = None,
    profile: ValidationProfile | None = None,
) -> bool:
    """Return True if source exceeds length, vocab, syntax, or register limits."""
    if profile is not None:
        active_whitelist = profile.whitelist
        max_words = profile.max_words
        max_subclauses = profile.max_subclauses_per_sent
        max_smixut = profile.max_smixut_per_sent
        max_passives = profile.max_passives_per_sent
        max_clitics = profile.max_bound_clitics_per_sent
        forbid_lit = profile.forbid_literary_register
    else:
        active_whitelist = load_whitelist() if whitelist is None else whitelist
        max_words = SIMPLE_MAX_WORDS_PER_SENTENCE
        max_subclauses = None
        max_smixut = None
        max_passives = None
        max_clitics = None
        forbid_lit = False
    if count_words(source.text) > max_words:
        return True
    if (
        any(
            cond is not None
            for cond in (max_subclauses, max_smixut, max_passives, max_clitics)
        )
        or forbid_lit
    ):
        syn = measure_syntax(source)
        if max_subclauses is not None and syn.max_subclauses_per_sent > max_subclauses:
            return True
        if max_smixut is not None and syn.smixut_per_sent > max_smixut:
            return True
        if max_passives is not None and syn.passives_per_sent > max_passives:
            return True
        if max_clitics is not None and syn.bound_clitics_per_sent > max_clitics:
            return True
        if forbid_lit and syn.literary_register_count > 0:
            return True
    return len(offlist_lemmas(source, active_whitelist)) > 0


def digit_sequences(text: str) -> list[str]:
    """Return the digit runs in text, in order, ignoring thousands commas."""
    return DIGIT_RUN.findall(THOUSANDS_COMMA.sub("", text))


def proper_noun_tokens(sentence: AnalyzedSentence) -> list[Token]:
    """Return the proper-noun tokens, in order, without repeated surfaces."""
    found = []
    surfaces = set()
    for token in sentence.tokens:
        if token.is_proper_noun and token.surface not in surfaces:
            surfaces.add(token.surface)
            found.append(token)
    return found


def bare_word(token: Token) -> str:
    """Return the surface without the punctuation around it."""
    return token.surface.strip(string.punctuation + " ")


def name_forms(token: Token) -> list[str]:
    """Return the spellings that count as keeping a proper noun.

    The lemma alone is not enough: for a name it does not know, the
    analyzer often gives the lemma of a different, known name.

    Forms are folded (see fold_for_matching).

    Example: surface "(Gascoigne," lemma "Clayton"
             ->  ["clayton", "gascoigne"]; a word starting with a
             one-letter prefix also gives the word without it.
    """
    word = fold_for_matching(bare_word(token))
    forms = [fold_for_matching(form) for form in (token.lemma, word) if form]
    if len(word) > 2 and word[0] in ONE_LETTER_PREFIXES:
        forms.append(word[1:])
    return forms


def all_lemmas(sentence: AnalyzedSentence) -> set[str]:
    """Return every non-missing lemma in the sentence."""
    lemmas = set()
    for token in sentence.tokens:
        if token.lemma is not None:
            lemmas.add(token.lemma)
    return lemmas


# --- The checks: each returns a Failure or None -----------------------------


def check_output_is_hebrew(output_text: str) -> Failure | None:
    ratio = hebrew_letter_ratio(output_text)
    if ratio < MIN_HEBREW_LETTER_RATIO:
        return Failure(
            FailureReason.OUTPUT_NOT_HEBREW, f"Hebrew letter ratio {ratio:.2f}"
        )
    return None


def check_changed(source_text: str, output_text: str) -> Failure | None:
    if normalize_for_dedup(source_text) == normalize_for_dedup(output_text):
        return Failure(FailureReason.UNCHANGED, "output equals source")
    return None


def source_noun_lemmas(sentence: AnalyzedSentence) -> list[str]:
    """Return unique non-name noun lemmas in sentence, in order."""
    nouns = []
    for token in sentence.tokens:
        if token.pos != "NOUN" or token.is_proper_noun:
            continue
        lemma = countable_lemma(token)
        if lemma is not None and lemma not in nouns:
            nouns.append(lemma)
    return nouns


def first_sentence_tokens(sentence: AnalyzedSentence) -> list[Token]:
    """Return tokens up through the first sentence-ending punctuation."""
    tokens = []
    for token in sentence.tokens:
        tokens.append(token)
        if token.surface in TERMINAL_PUNCTUATION:
            break
    return tokens


def third_person_pronouns(tokens: list[Token]) -> set[str]:
    """Return 3rd-person subject pronoun forms present in tokens."""
    found = set()
    for token in tokens:
        if token.pos != "PRON":
            continue
        word = bare_word(token)
        if word in THIRD_PERSON_SUBJECT_PRONOUNS:
            found.add(word)
        elif token.lemma in THIRD_PERSON_SUBJECT_PRONOUNS:
            found.add(token.lemma)
    return found


def check_lemmas_on_list(
    source: AnalyzedSentence,
    output: AnalyzedSentence,
    whitelist: frozenset[str],
    max_kept_source_nouns: int = 0,
    allow_kept_source_lemmas: bool = False,
) -> Failure | None:
    # Names from the source are allowed even if the analyzer tags them as
    # common nouns in the output, or gives them a different lemma there.
    source_names = set()
    for token in proper_noun_tokens(source):
        source_names.update(name_forms(token))
    allowed_source_lemmas = (
        {
            lemma
            for token in source.tokens
            if (lemma := countable_lemma(token)) is not None
        }
        if allow_kept_source_lemmas
        else set()
    )
    allowed_source_nouns = (
        set(source_noun_lemmas(source)) if max_kept_source_nouns > 0 else set()
    )
    kept_source_nouns: list[str] = []
    lemmas = []
    for token in output.tokens:
        lemma = countable_lemma(token)
        if lemma is None or lemma in whitelist or lemma in lemmas:
            continue
        if source_names.intersection(name_forms(token)):
            continue
        if allow_kept_source_lemmas and lemma in allowed_source_lemmas:
            continue
        if (
            max_kept_source_nouns > 0
            and token.pos == "NOUN"
            and not token.is_proper_noun
            and lemma in allowed_source_nouns
            and (
                lemma in kept_source_nouns
                or len(kept_source_nouns) < max_kept_source_nouns
            )
        ):
            if lemma not in kept_source_nouns:
                kept_source_nouns.append(lemma)
            continue
        lemmas.append(lemma)
    if lemmas:
        return Failure(FailureReason.OFF_LIST_LEMMA, ", ".join(lemmas))
    return None


def check_simplification_progress(
    source: AnalyzedSentence,
    output: AnalyzedSentence,
    whitelist: frozenset[str],
    max_words: int,
    max_kept_source_nouns: int,
    require_progress: bool,
) -> Failure | None:
    """Block trivial edits when kept source nouns are permitted."""
    if not require_progress or max_kept_source_nouns <= 0:
        return None
    kept_nouns = set(offlist_lemmas(output, whitelist)) & set(
        source_noun_lemmas(source)
    )
    if not kept_nouns:
        return None
    reduced_offlist = len(offlist_lemmas(output, whitelist)) < len(
        offlist_lemmas(source, whitelist)
    )
    split_long_source = count_words(source.text) > max_words and all(
        count_words(s) <= max_words for s in split_sentences(output.text)
    )
    if reduced_offlist or split_long_source:
        return None
    return Failure(
        FailureReason.NO_SIMPLIFICATION,
        "kept source off-list noun without reducing hard words or splitting",
    )


def check_overall_length(
    source_text: str, output_text: str, max_length_ratio: float = MAX_LENGTH_RATIO
) -> Failure | None:
    # A rewrite much longer than its source has probably added content.
    limit = max_length_ratio * count_words(source_text)
    if count_words(output_text) > limit:
        detail = f"{count_words(output_text)} words, limit {limit:.0f}"
        return Failure(FailureReason.TOO_LONG_OVERALL, detail)
    return None


def check_min_length(
    source_text: str, output_text: str, min_length_ratio: float
) -> Failure | None:
    # A rewrite much shorter than its source has likely omitted clauses.
    if min_length_ratio <= 0:
        return None
    limit = min_length_ratio * count_words(source_text)
    if count_words(output_text) < limit:
        detail = f"{count_words(output_text)} words, min {limit:.0f}"
        return Failure(FailureReason.TOO_SHORT_OVERALL, detail)
    return None


def check_no_new_pronouns(
    source: AnalyzedSentence, output: AnalyzedSentence, forbid: bool
) -> Failure | None:
    """Reject outputs introducing ungrounded 3rd-person pronouns in sentence 1."""
    if not forbid:
        return None
    source_pronouns = third_person_pronouns(source.tokens)
    output_first_pronouns = third_person_pronouns(first_sentence_tokens(output))
    added = sorted(output_first_pronouns - source_pronouns)
    if added:
        return Failure(FailureReason.NEW_PRONOUN, ", ".join(added))
    return None


def check_noun_retention(
    source: AnalyzedSentence, output: AnalyzedSentence, min_retention: float
) -> Failure | None:
    """Require at least min_retention of source content nouns in the output."""
    if min_retention <= 0:
        return None
    nouns = source_noun_lemmas(source)
    if not nouns:
        return None
    output_lemmas = all_lemmas(output)
    kept = sum(1 for noun in nouns if noun in output_lemmas)
    ratio = kept / len(nouns)
    if ratio < min_retention:
        missing = [noun for noun in nouns if noun not in output_lemmas]
        detail = f"{kept}/{len(nouns)} ({ratio:.0%}), missing {', '.join(missing)}"
        return Failure(FailureReason.NOUN_DROPPED, detail)
    return None


def verb_tenses(sentence: AnalyzedSentence) -> set[str]:
    """Return distinct Tense morphological features across finite verbs."""
    tenses = set()
    for token in sentence.tokens:
        if token.pos in ("VERB", "AUX"):
            tense = token.features.get("Tense")
            if tense:
                tenses.add(tense)
    return tenses


def check_tense_kept(
    source: AnalyzedSentence, output: AnalyzedSentence, forbid: bool
) -> Failure | None:
    """Reject rewrites that drop every original verb tense (e.g. Pres -> Past)."""
    if not forbid:
        return None
    src_tenses = verb_tenses(source)
    out_tenses = verb_tenses(output)
    if src_tenses and out_tenses and not (src_tenses & out_tenses):
        detail = (
            f"source {', '.join(sorted(src_tenses))} -> "
            f"output {', '.join(sorted(out_tenses))}"
        )
        return Failure(FailureReason.TENSE_CHANGED, detail)
    return None


def check_sentence_lengths(
    output_text: str, max_words: int = SIMPLE_MAX_WORDS_PER_SENTENCE
) -> Failure | None:
    too_long = []
    for sentence in split_sentences(output_text):
        if count_words(sentence) > max_words:
            too_long.append(str(count_words(sentence)))
    if too_long:
        detail = "word counts " + ", ".join(too_long)
        return Failure(FailureReason.SENTENCE_TOO_LONG, detail)
    return None


def check_sentence_count(
    output_text: str, max_sentences: int = SIMPLE_MAX_SENTENCES
) -> Failure | None:
    count = len(split_sentences(output_text))
    if count > max_sentences:
        return Failure(FailureReason.TOO_MANY_SENTENCES, f"{count} sentences")
    return None


def check_numbers_kept(source_text: str, output_text: str) -> Failure | None:
    output_numbers = set(digit_sequences(output_text))
    missing = []
    for number in digit_sequences(source_text):
        if number not in output_numbers and number not in missing:
            missing.append(number)
    if missing:
        return Failure(FailureReason.NUMBER_MISSING, ", ".join(missing))
    return None


ACRONYM_EXPANSIONS: dict[str, tuple[str, ...]] = {
    "צהל": ("צבא",),
    "ארהב": ("ארצות הברית", "אמריקה"),
    "בגץ": ("בית המשפט",),
    "אום": ("אומות מאוחדות",),
}

WEEKDAY_NAMES = frozenset({"ראשון", "שני", "שלישי", "רביעי", "חמישי", "שישי", "שבת"})


def _is_court_tier_descriptor(tokens: list[Token], idx: int, output_text: str) -> bool:
    """Allow 'בית משפט השלום' -> 'בית המשפט' while keeping person names strict."""
    if idx <= 0:
        return False
    prev_word = fold_for_matching(bare_word(tokens[idx - 1]))
    cur_word = fold_for_matching(bare_word(tokens[idx]))
    return (
        cur_word in {"שלום", "השלום"}
        and "משפט" in prev_word
        and ("בית משפט" in output_text or "בית המשפט" in output_text)
    )


def check_names_kept(
    source: AnalyzedSentence, output: AnalyzedSentence
) -> Failure | None:
    # A name counts as kept if any of its forms is a lemma of the output or
    # appears in the output text, so a change of prefix letter or of tagging
    # is not a miss. A missing name is reported by its surface spelling.
    # Month names are skipped: a date can be restated without them, and a
    # dropped day or year is caught by check_numbers_kept.
    output_lemmas = {fold_for_matching(lemma) for lemma in all_lemmas(output)}
    output_text = fold_for_matching(output.text)
    month_names = load_month_names()
    missing = []
    seen_surfaces: set[str] = set()
    for idx, token in enumerate(source.tokens):
        if not token.is_proper_noun or token.surface in seen_surfaces:
            continue
        seen_surfaces.add(token.surface)
        forms = name_forms(token)
        if any(form in month_names or form in WEEKDAY_NAMES for form in forms):
            continue
        if _is_court_tier_descriptor(source.tokens, idx, output_text):
            continue
        expanded = any(
            exp in output_text
            for form in forms
            for exp in ACRONYM_EXPANSIONS.get(
                form.replace('"', "").replace("״", ""), ()
            )
        )
        if not expanded and not any(
            form in output_lemmas or form in output_text for form in forms
        ):
            missing.append(bare_word(token))
    if missing:
        return Failure(FailureReason.NAME_MISSING, ", ".join(missing))
    return None


def check_meaning_kept(
    similarity: float, min_similarity: float = MIN_SIMILARITY
) -> Failure | None:
    if similarity < min_similarity:
        return Failure(FailureReason.MEANING_DRIFT, f"similarity {similarity:.3f}")
    return None


def check_unknown_verb(
    source: AnalyzedSentence, output: AnalyzedSentence
) -> Failure | None:
    """Reject outputs introducing a non-PROPN verb with lemma=None."""
    src_words = {bare_word(t) for t in source.tokens}
    bad = [
        bare_word(t)
        for t in output.tokens
        if t.pos in ("VERB", "AUX")
        and not t.is_proper_noun
        and t.lemma is None
        and bare_word(t) not in src_words
    ]
    if bad:
        return Failure(FailureReason.CORRUPTED_VERB, ", ".join(bad))
    return None


def contains_unknown_verb(source: AnalyzedSentence, output: AnalyzedSentence) -> bool:
    """Return True if output introduces a non-PROPN verb with lemma=None."""
    return check_unknown_verb(source, output) is not None


def check_syntax_complexity(
    output: AnalyzedSentence,
    max_subclauses_per_sent: int | None,
    max_smixut_per_sent: int | None,
) -> Failure | None:
    """Reject outputs exceeding the target level's UD clause or smikhut bounds."""
    if max_subclauses_per_sent is None and max_smixut_per_sent is None:
        return None
    metrics = measure_syntax(output)
    reasons: list[str] = []
    if (
        max_subclauses_per_sent is not None
        and metrics.max_subclauses_per_sent > max_subclauses_per_sent
    ):
        reasons.append(
            f"subclauses/sent {metrics.max_subclauses_per_sent} > "
            f"{max_subclauses_per_sent}"
        )
    if (
        max_smixut_per_sent is not None
        and metrics.smixut_per_sent > max_smixut_per_sent
    ):
        reasons.append(
            f"smixut/sent {metrics.smixut_per_sent:.1f} > {max_smixut_per_sent}"
        )
    if reasons:
        return Failure(FailureReason.TOO_COMPLEX_SYNTAX, "; ".join(reasons))
    return None


def check_register_and_voice(
    output: AnalyzedSentence,
    max_passives_per_sent: int | None,
    max_bound_clitics_per_sent: int | None,
    forbid_literary_register: bool,
) -> Failure | None:
    """Reject outputs breaking target CEFR voice, clitic, or register limits."""
    if (
        max_passives_per_sent is None
        and max_bound_clitics_per_sent is None
        and not forbid_literary_register
    ):
        return None
    metrics = measure_syntax(output)
    reasons: list[str] = []
    if (
        max_passives_per_sent is not None
        and metrics.passives_per_sent > max_passives_per_sent
    ):
        reasons.append(
            f"passives/sent {metrics.passives_per_sent:.1f} > {max_passives_per_sent}"
        )
    if (
        max_bound_clitics_per_sent is not None
        and metrics.bound_clitics_per_sent > max_bound_clitics_per_sent
    ):
        reasons.append(
            f"clitics/sent {metrics.bound_clitics_per_sent:.1f} > "
            f"{max_bound_clitics_per_sent}"
        )
    if forbid_literary_register and metrics.literary_register_count > 0:
        reasons.append(f"literary={metrics.literary_register_count}")
    if reasons:
        return Failure(FailureReason.REGISTER_TOO_FORMAL, "; ".join(reasons))
    return None


def check_pair(
    source: AnalyzedSentence,
    output: AnalyzedSentence,
    similarity: float,
    whitelist: frozenset[str] | None = None,
    profile: ValidationProfile | None = None,
    *,
    prev_context: str = "",
    nli_function: NLIFunction | None = None,
    run_nli: str = "on_alert",
) -> ValidationResult:
    """Run checks on an analyzed pair, including Tier 0 structure and Tier 1 NLI."""
    active = profile if profile is not None else default_profile(whitelist)
    outcomes = [
        check_output_is_hebrew(output.text),
        check_changed(source.text, output.text),
        check_lemmas_on_list(
            source,
            output,
            active.whitelist,
            active.max_kept_source_nouns,
            active.allow_kept_source_lemmas,
        )
        if active.check_offlist
        else None,
        check_simplification_progress(
            source,
            output,
            active.whitelist,
            active.max_words,
            active.max_kept_source_nouns,
            active.require_simplification_progress,
        ),
        check_sentence_lengths(output.text, active.max_words),
        check_sentence_count(output.text, active.max_sentences),
        check_overall_length(source.text, output.text, active.max_length_ratio),
        check_min_length(source.text, output.text, active.min_length_ratio),
        check_numbers_kept(source.text, output.text),
        check_names_kept(source, output),
        check_no_new_pronouns(source, output, active.forbid_new_pronouns),
        check_noun_retention(source, output, active.min_noun_retention),
        check_tense_kept(source, output, active.forbid_tense_shift),
        check_meaning_kept(similarity, active.min_similarity),
        check_syntax_complexity(
            output, active.max_subclauses_per_sent, active.max_smixut_per_sent
        ),
        check_register_and_voice(
            output,
            active.max_passives_per_sent,
            active.max_bound_clitics_per_sent,
            active.forbid_literary_register,
        ),
    ]
    failures: list[Failure] = [o for o in outcomes if o is not None]

    alerts = inspect_structure(source, output) if active.enforce_factuality else []
    for alert in alerts:
        if alert.hard_reject:
            failures.append(Failure(alert.reason, alert.detail))

    needs_nli = nli_function is not None and (
        run_nli == "always"
        or (run_nli == "on_alert" and any(not a.hard_reject for a in alerts))
    )
    if needs_nli and not failures and nli_function is not None:
        premise = (
            f"{prev_context.strip()} {source.text}".strip()
            if prev_context.strip()
            else source.text
        )
        nli_failure = check_nli_forward(
            premise,
            output.text,
            nli_function,
            thresholds=active.nli_thresholds,
        )
        if nli_failure is not None:
            failures.append(nli_failure)

    return ValidationResult(
        passed=not failures, failures=failures, similarity=similarity
    )


# --- Model-backed entry points -----------------------------------------------


@functools.cache
def get_similarity_model():
    """Return the LaBSE sentence-embedding model, loading it on first use."""
    # Imported here so that tests using a fake similarity never load it.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        SIMILARITY_MODEL, revision=SIMILARITY_REVISION, device=detect_device()
    )


def labse_similarities(sources: list[str], outputs: list[str]) -> list[float]:
    """Return the cosine similarity of each (source, output) pair."""
    model = get_similarity_model()
    source_vectors = model.encode(sources, normalize_embeddings=True)
    output_vectors = model.encode(outputs, normalize_embeddings=True)
    # Vectors are unit length, so the dot product is the cosine similarity.
    similarities = []
    for source_vector, output_vector in zip(
        source_vectors, output_vectors, strict=True
    ):
        similarities.append(float(source_vector @ output_vector))
    return similarities


def validate_many(
    pairs: list[tuple[str, str]],
    analyze_function: AnalyzeFunction = analyze,
    similarity_function: SimilarityFunction = labse_similarities,
    whitelist: frozenset[str] | None = None,
    profile: ValidationProfile | None = None,
    *,
    prev_contexts: list[str] | None = None,
    nli_function: NLIFunction | None = None,
    run_nli: str = "on_alert",
) -> list[ValidationResult]:
    """Validate (source, output) pairs, batching the model calls."""
    active = profile if profile is not None else default_profile(whitelist)
    source_texts = []
    output_texts = []
    for source_text, output_text in pairs:
        source_texts.append(source_text)
        output_texts.append(output_text)

    analyzed = analyze_function(source_texts + output_texts)
    analyzed_sources = analyzed[: len(pairs)]
    analyzed_outputs = analyzed[len(pairs) :]
    similarities = similarity_function(source_texts, output_texts)

    results = []
    for index in range(len(pairs)):
        ctx = prev_contexts[index] if prev_contexts is not None else ""
        result = check_pair(
            analyzed_sources[index],
            analyzed_outputs[index],
            similarities[index],
            profile=active,
            prev_context=ctx,
            nli_function=nli_function,
            run_nli=run_nli,
        )
        results.append(result)
    return results


def validate(
    source_text: str,
    output_text: str,
    profile: ValidationProfile | None = None,
) -> ValidationResult:
    """Validate one pair. Use validate_many for more than a few pairs."""
    return validate_many([(source_text, output_text)], profile=profile)[0]
