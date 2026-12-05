"""Record types shared across pipeline steps.

Records are frozen dataclasses rather than dicts, so a typo in a field name
is an error instead of a silent new key, and editors can autocomplete fields.

Example:
    Token(surface="...", lemma="...", pos="NOUN", is_proper_noun=False,
          features={"Gender": "Fem", "Number": "Sing"})

Terms such as lemma and part of speech are defined in docs/GLOSSARY.md.
More record types (for example generation results) are added in the
steps that first need them.
"""

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


@dataclass(frozen=True)
class Token:
    """One whitespace-separated word as the analyzer sees it."""

    surface: str
    # None when the analyzer gave no usable lemma. Callers must handle None.
    lemma: str | None
    # Universal Dependencies tag such as NOUN, VERB, ADJ, ADV, ADP, PROPN.
    pos: str
    is_proper_noun: bool
    features: dict[str, str] = field(default_factory=dict)
    # Parts of speech of the letters attached to the front of the word, e.g.
    # ("CCONJ", "DET") for "and the". See docs/GLOSSARY.md (prefix).
    prefixes: tuple[str, ...] = ()
    # Universal Dependencies arc label and head index from dictabert-joint syntax.
    dep_func: str = ""
    dep_head_idx: int = -1
    has_suffix: bool = False


@dataclass(frozen=True)
class AnalyzedSentence:
    """A sentence together with the analyzer's reading of each word."""

    text: str
    tokens: list[Token]
    ner_entities: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class SourceSentence:
    """A Wikipedia sentence chosen for simplification (one line of sources.jsonl)."""

    # Matches ^[a-zA-Z0-9_-]{1,64}$ because it becomes the batch custom_id.
    id: str
    # Used to keep all sentences of one article in the same split (Step 5).
    article_id: str
    article_title: str
    text: str
    n_words: int
    offlist_lemmas: list[str]
    # "train", "dev" or "test", from a hash of article_id (see splits.py).
    split: str | None = None


def token_from_dict(data: dict) -> Token:
    """Rebuild a Token from its JSON form (as written by jsonl_io)."""
    return Token(
        surface=data["surface"],
        lemma=data["lemma"],
        pos=data["pos"],
        is_proper_noun=data["is_proper_noun"],
        features=dict(data["features"]),
        prefixes=tuple(data.get("prefixes", ())),
        dep_func=str(data.get("dep_func", "")),
        dep_head_idx=int(data.get("dep_head_idx", -1)),
        has_suffix=bool(data.get("has_suffix", False)),
    )


def analyzed_sentence_from_dict(data: dict) -> AnalyzedSentence:
    """Rebuild an AnalyzedSentence from its JSON form (as written by jsonl_io)."""
    tokens = []
    for token_data in data["tokens"]:
        tokens.append(token_from_dict(token_data))
    return AnalyzedSentence(
        text=data["text"],
        tokens=tokens,
        ner_entities=list(data.get("ner_entities", ())),
    )


class FailureReason(StrEnum):
    """Why the validator rejected a simplification. See validator.py."""

    OUTPUT_NOT_HEBREW = "OUTPUT_NOT_HEBREW"
    UNCHANGED = "UNCHANGED"
    OFF_LIST_LEMMA = "OFF_LIST_LEMMA"
    SENTENCE_TOO_LONG = "SENTENCE_TOO_LONG"
    TOO_MANY_SENTENCES = "TOO_MANY_SENTENCES"
    TOO_LONG_OVERALL = "TOO_LONG_OVERALL"
    NUMBER_MISSING = "NUMBER_MISSING"
    NAME_MISSING = "NAME_MISSING"
    MEANING_DRIFT = "MEANING_DRIFT"
    TOO_SHORT_OVERALL = "TOO_SHORT_OVERALL"
    NEW_PRONOUN = "NEW_PRONOUN"
    NOUN_DROPPED = "NOUN_DROPPED"
    NO_SIMPLIFICATION = "NO_SIMPLIFICATION"
    TENSE_CHANGED = "TENSE_CHANGED"
    CORRUPTED_VERB = "CORRUPTED_VERB"
    NEGATION_MISMATCH = "NEGATION_MISMATCH"
    ATTRIBUTION_ERROR = "ATTRIBUTION_ERROR"
    MODALITY_CHANGED = "MODALITY_CHANGED"
    QUANTIFIER_CHANGED = "QUANTIFIER_CHANGED"
    CAUSAL_OR_CONDITIONAL_ERROR = "CAUSAL_OR_CONDITIONAL_ERROR"
    TEMPORAL_OR_COMPARATIVE_ERROR = "TEMPORAL_OR_COMPARATIVE_ERROR"
    ROLE_SWAPPED = "ROLE_SWAPPED"
    NLI_CONTRADICTION = "NLI_CONTRADICTION"
    UNSUPPORTED_CLAIM = "UNSUPPORTED_CLAIM"
    OMISSION_CRITICAL = "OMISSION_CRITICAL"
    TOO_COMPLEX_SYNTAX = "TOO_COMPLEX_SYNTAX"
    REGISTER_TOO_FORMAL = "REGISTER_TOO_FORMAL"


@dataclass(frozen=True)
class Failure:
    """One failed validator check."""

    reason: FailureReason
    # Human-readable specifics, e.g. which lemmas were off the list.
    detail: str


@dataclass(frozen=True)
class ValidationResult:
    """The validator's verdict on one (source, output) pair."""

    passed: bool
    # Every failed check, not only the first: the histogram of reasons is
    # used to improve the prompt.
    failures: list[Failure]
    # LaBSE cosine similarity between source and output (-1 to 1).
    similarity: float
