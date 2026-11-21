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

from hebsimp.analyzer import analyze
from hebsimp.config import (
    MAX_LENGTH_RATIO,
    MIN_HEBREW_LETTER_RATIO,
    MIN_SIMILARITY,
    MONTH_NAMES_PATH,
    SIMILARITY_MODEL,
    SIMILARITY_REVISION,
    SIMPLE_MAX_SENTENCES,
    SIMPLE_MAX_WORDS_PER_SENTENCE,
)
from hebsimp.hebrew_text import (
    ONE_LETTER_PREFIXES,
    count_words,
    fold_for_matching,
    hebrew_letter_ratio,
    normalize_for_dedup,
    split_sentences,
)
from hebsimp.records import (
    AnalyzedSentence,
    Failure,
    FailureReason,
    Token,
    ValidationResult,
)
from hebsimp.runtime import detect_device
from hebsimp.whitelist import countable_lemma, load_whitelist

# A comma between two digits is a thousands separator: "1,000" -> "1000".
THOUSANDS_COMMA = re.compile(r"(?<=\d),(?=\d)")
DIGIT_RUN = re.compile(r"\d+")

AnalyzeFunction = Callable[[list[str]], list[AnalyzedSentence]]
SimilarityFunction = Callable[[list[str], list[str]], list[float]]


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
    source: AnalyzedSentence, whitelist: frozenset[str] | None = None
) -> bool:
    """Return True when the source has an off-list content lemma or is too long."""
    if whitelist is None:
        whitelist = load_whitelist()
    if count_words(source.text) > SIMPLE_MAX_WORDS_PER_SENTENCE:
        return True
    return len(offlist_lemmas(source, whitelist)) > 0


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


def check_lemmas_on_list(
    source: AnalyzedSentence, output: AnalyzedSentence, whitelist: frozenset[str]
) -> Failure | None:
    # Names from the source are allowed even if the analyzer tags them as
    # common nouns in the output, or gives them a different lemma there.
    source_names = set()
    for token in proper_noun_tokens(source):
        source_names.update(name_forms(token))
    lemmas = []
    for token in output.tokens:
        lemma = countable_lemma(token)
        if lemma is None or lemma in whitelist or lemma in lemmas:
            continue
        if not source_names.intersection(name_forms(token)):
            lemmas.append(lemma)
    if lemmas:
        return Failure(FailureReason.OFF_LIST_LEMMA, ", ".join(lemmas))
    return None


def check_overall_length(source_text: str, output_text: str) -> Failure | None:
    # A rewrite much longer than its source has probably added content.
    limit = MAX_LENGTH_RATIO * count_words(source_text)
    if count_words(output_text) > limit:
        detail = f"{count_words(output_text)} words, limit {limit:.0f}"
        return Failure(FailureReason.TOO_LONG_OVERALL, detail)
    return None


def check_sentence_lengths(output_text: str) -> Failure | None:
    too_long = []
    for sentence in split_sentences(output_text):
        if count_words(sentence) > SIMPLE_MAX_WORDS_PER_SENTENCE:
            too_long.append(str(count_words(sentence)))
    if too_long:
        detail = "word counts " + ", ".join(too_long)
        return Failure(FailureReason.SENTENCE_TOO_LONG, detail)
    return None


def check_sentence_count(output_text: str) -> Failure | None:
    count = len(split_sentences(output_text))
    if count > SIMPLE_MAX_SENTENCES:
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
    for token in proper_noun_tokens(source):
        forms = name_forms(token)
        if any(form in month_names for form in forms):
            continue
        if not any(form in output_lemmas or form in output_text for form in forms):
            missing.append(bare_word(token))
    if missing:
        return Failure(FailureReason.NAME_MISSING, ", ".join(missing))
    return None


def check_meaning_kept(similarity: float) -> Failure | None:
    if similarity < MIN_SIMILARITY:
        return Failure(FailureReason.MEANING_DRIFT, f"similarity {similarity:.3f}")
    return None


def check_pair(
    source: AnalyzedSentence,
    output: AnalyzedSentence,
    similarity: float,
    whitelist: frozenset[str],
) -> ValidationResult:
    """Run every check on an analyzed pair and collect all failures."""
    outcomes = [
        check_output_is_hebrew(output.text),
        check_changed(source.text, output.text),
        check_lemmas_on_list(source, output, whitelist),
        check_sentence_lengths(output.text),
        check_sentence_count(output.text),
        check_overall_length(source.text, output.text),
        check_numbers_kept(source.text, output.text),
        check_names_kept(source, output),
        check_meaning_kept(similarity),
    ]
    failures = []
    for outcome in outcomes:
        if outcome is not None:
            failures.append(outcome)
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
) -> list[ValidationResult]:
    """Validate (source, output) pairs, batching the model calls."""
    if whitelist is None:
        whitelist = load_whitelist()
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
        result = check_pair(
            analyzed_sources[index],
            analyzed_outputs[index],
            similarities[index],
            whitelist,
        )
        results.append(result)
    return results


def validate(source_text: str, output_text: str) -> ValidationResult:
    """Validate one pair. Use validate_many for more than a few pairs."""
    return validate_many([(source_text, output_text)])[0]
