"""Record types shared across pipeline steps.

Records are frozen dataclasses rather than dicts, so a typo in a field name
is an error instead of a silent new key, and editors can autocomplete fields.

Example:
    Token(surface="...", lemma="...", pos="NOUN", is_proper_noun=False,
          features={"Gender": "Fem", "Number": "Sing"})

Terms such as lemma and part of speech are defined in docs/GLOSSARY.md.
More record types (validation results, generation results) are added in the
steps that first need them.
"""

from dataclasses import dataclass, field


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


@dataclass(frozen=True)
class AnalyzedSentence:
    """A sentence together with the analyzer's reading of each word."""

    text: str
    tokens: list[Token]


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
