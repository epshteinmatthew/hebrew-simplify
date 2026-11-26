"""The fallback simplifier: replace hard words one at a time, change nothing else.

It will miss a lot, and that is acceptable: it must almost never damage a
sentence. For each hard word (a content word whose lemma is not on the
whitelist, names excepted), rarest first, the word is masked and the masked
language model proposes replacements. A replacement is kept only if the
analyzer confirms it is an easy word with the same part of speech, the same
attached prefixes and the same agreement features (gender, number, person,
tense), the new word means nearly the same as the old one, and the new
sentence still means the same as the original (both by LaBSE).
Vocabulary only: there are no grammar rules in this version. Terms are
defined in docs/GLOSSARY.md.

Example (hard word in angle brackets):
    substitute_hard_words(<a sentence with one <rare word> in it>, ...)
    ->  SubstitutionResult(text=<the same sentence with a common word>,
                           changes=[Change(position=3, old_word=..., new_word=...)])

Known limit: one mask is filled with one entry of the model's vocabulary,
so a replacement that the model splits into several pieces, or that needs
two words, can never be proposed. Some good replacements are unreachable.
"""

import functools
import unicodedata
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from hebsimp.analyzer import analyze
from hebsimp.config import (
    AGREEMENT_FEATURES,
    MASKED_LM_MODEL,
    MASKED_LM_REVISION,
    MIN_SIMILARITY,
    MIN_WORD_SIMILARITY,
    SUBSTITUTE_TOP_K,
)
from hebsimp.device import detect_device
from hebsimp.records import AnalyzedSentence, Token
from hebsimp.whitelist import (
    LEMMA_COUNTS_PATH,
    countable_lemma,
    is_all_hebrew_letters,
    load_whitelist,
)

AnalyzeFunction = Callable[[list[str]], list[AnalyzedSentence]]
# (masked sentence, top_k) -> candidate words, best first.
ProposeFunction = Callable[[str, int], list[str]]
# (original sentence, new sentences) -> similarity of each new one to it.
SimilarityFunction = Callable[[list[str], list[str]], list[float]]

# Stands for the word being replaced in the masked sentence; the proposer
# swaps it for the model's own mask token.
MASK_PLACEHOLDER = "<mask>"


class Rejection(StrEnum):
    """Why a proposed replacement was not used."""

    NOT_A_HEBREW_WORD = "NOT_A_HEBREW_WORD"
    WORD_COUNT_CHANGED = "WORD_COUNT_CHANGED"
    NO_LEMMA = "NO_LEMMA"
    SAME_LEMMA = "SAME_LEMMA"
    NOT_ON_WHITELIST = "NOT_ON_WHITELIST"
    POS_CHANGED = "POS_CHANGED"
    PREFIXES_CHANGED = "PREFIXES_CHANGED"
    AGREEMENT_CHANGED = "AGREEMENT_CHANGED"
    WORD_MEANING_CHANGED = "WORD_MEANING_CHANGED"
    MEANING_DRIFT = "MEANING_DRIFT"


@dataclass(frozen=True)
class HardWord:
    """A word to replace: its token index in the analysis, and the token."""

    position: int
    token: Token


@dataclass(frozen=True)
class Similarity:
    """LaBSE similarity of a candidate: the new sentence to the original
    sentence, and the new word to the original word (each -1 to 1)."""

    sentence: float
    word: float


@dataclass(frozen=True)
class Change:
    """One replaced word. position is the token index in the sentence."""

    position: int
    old_word: str
    new_word: str


@dataclass(frozen=True)
class SubstitutionResult:
    """The fallback's output for one sentence."""

    text: str
    changes: list[Change]
    # Lemmas of the hard words that were left unchanged.
    remaining_hard_words: list[str]
    # How many candidates each rule rejected, over all hard words.
    rejections: Counter[str] = field(default_factory=Counter)


@dataclass(frozen=True)
class FallbackTools:
    """The models the fallback uses, swappable for fakes in tests."""

    analyze_function: AnalyzeFunction
    propose_function: ProposeFunction
    similarity_function: SimilarityFunction
    whitelist: frozenset[str]
    # Frequency rank of each lemma (1 = most frequent).
    lemma_ranks: dict[str, int]


# --- Lemma ranks ----------------------------------------------------------------


@functools.cache
def load_lemma_ranks(path: Path = LEMMA_COUNTS_PATH) -> dict[str, int]:
    """Return each lemma's frequency rank from data/lemma_counts.tsv."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run scripts/01_build_whitelist.py first."
        )
    ranks = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        rank, lemma, _count = line.split("\t")
        if rank.isdigit():
            ranks[lemma] = int(rank)
    return ranks


def rarity(lemma: str, lemma_ranks: dict[str, int]) -> int:
    """Return a sort key that puts rarer lemmas first (unseen lemmas rarest)."""
    return -lemma_ranks.get(lemma, len(lemma_ranks) + 1)


# --- Step 1: find the hard words ------------------------------------------------


def find_hard_words(
    sentence: AnalyzedSentence,
    whitelist: frozenset[str],
    lemma_ranks: dict[str, int],
) -> list[HardWord]:
    """Return the content words whose lemma is off the whitelist, rarest first."""
    hard_words = []
    for position, token in enumerate(sentence.tokens):
        lemma = countable_lemma(token)
        if lemma is not None and lemma not in whitelist:
            hard_words.append(HardWord(position, token))
    return sorted(hard_words, key=lambda word: rarity(word.token.lemma, lemma_ranks))


# --- Step 2: propose candidates ---------------------------------------------------


def without_marks(text: str) -> tuple[str, list[int]]:
    """Return text without niqqud (combining marks), and each kept character's index.

    The analyzer drops niqqud from token surfaces, so tokens are found in
    the text with the marks removed, then mapped back.
    """
    kept = []
    indexes = []
    for index, character in enumerate(text):
        if unicodedata.category(character) != "Mn":
            kept.append(character)
            indexes.append(index)
    return "".join(kept), indexes


def token_spans(sentence: AnalyzedSentence) -> list[tuple[int, int]]:
    """Return the (start, end) character span of each token in the text.

    A span includes any niqqud on the token's letters. Raises ValueError
    when a token cannot be found in order.
    """
    text = sentence.text
    bare, indexes = without_marks(text)
    spans = []
    cursor = 0
    for token in sentence.tokens:
        start = bare.find(token.surface, cursor)
        if start < 0 or not token.surface:
            raise ValueError(f"Token {token.surface!r} not found in the text.")
        cursor = start + len(token.surface)
        end = indexes[cursor - 1] + 1
        while end < len(text) and unicodedata.category(text[end]) == "Mn":
            end += 1
        spans.append((indexes[start], end))
    return spans


def replace_token(sentence: AnalyzedSentence, position: int, new_word: str) -> str:
    """Return the text with the token at position replaced by new_word."""
    start, end = token_spans(sentence)[position]
    return sentence.text[:start] + new_word + sentence.text[end:]


def propose_candidates(
    sentence: AnalyzedSentence, hard_word: HardWord, tools: FallbackTools
) -> list[str]:
    """Return the model's replacement words for the hard word, best first.

    The original word itself and anything that is not one Hebrew word
    (sub-word pieces, punctuation, Latin) are dropped here.
    """
    masked = replace_token(sentence, hard_word.position, MASK_PLACEHOLDER)
    candidates = []
    for word in tools.propose_function(masked, SUBSTITUTE_TOP_K):
        is_new = word != hard_word.token.surface and word not in candidates
        if is_new and is_all_hebrew_letters(word):
            candidates.append(word)
    return candidates


# --- Step 3: check each candidate ---------------------------------------------------


def agreement_matches(original: Token, candidate: Token) -> bool:
    """Return True when the candidate keeps every agreement feature of the original."""
    for feature in AGREEMENT_FEATURES:
        if feature not in original.features:
            continue
        if candidate.features.get(feature) != original.features[feature]:
            return False
    return True


def candidate_is_acceptable(
    original: Token,
    candidate: Token,
    similarity: Similarity,
    whitelist: frozenset[str],
) -> Rejection | None:
    """Return why the candidate must be rejected, or None if it is acceptable."""
    lemma = countable_lemma(candidate)
    if lemma is None:
        return Rejection.NO_LEMMA
    if lemma == original.lemma:
        return Rejection.SAME_LEMMA
    if lemma not in whitelist:
        return Rejection.NOT_ON_WHITELIST
    if candidate.pos != original.pos:
        return Rejection.POS_CHANGED
    if candidate.prefixes != original.prefixes:
        return Rejection.PREFIXES_CHANGED
    if not agreement_matches(original, candidate):
        return Rejection.AGREEMENT_CHANGED
    # The word itself must mean nearly the same. Sentence similarity alone
    # barely moves when one word changes, so it let through swaps such as
    # genetics -> astronomy.
    if similarity.word < MIN_WORD_SIMILARITY:
        return Rejection.WORD_MEANING_CHANGED
    if similarity.sentence < MIN_SIMILARITY:
        return Rejection.MEANING_DRIFT
    return None


def best_replacement(
    current: AnalyzedSentence,
    original_text: str,
    hard_word: HardWord,
    tools: FallbackTools,
    rejections: Counter[str],
) -> AnalyzedSentence | None:
    """Return the analyzed sentence with the best acceptable candidate, or None.

    All candidates for one word are analyzed in one call. Each new sentence
    is compared with the original sentence (not the current one), and each
    candidate word with the original word, in one similarity call each.
    """
    candidates = propose_candidates(current, hard_word, tools)
    if not candidates:
        return None
    texts = [replace_token(current, hard_word.position, word) for word in candidates]
    analyzed = tools.analyze_function(texts)
    sentence_scores = tools.similarity_function([original_text] * len(texts), texts)
    old_words = [hard_word.token.surface] * len(candidates)
    word_scores = tools.similarity_function(old_words, candidates)
    for new_sentence, sentence_score, word_score in zip(
        analyzed, sentence_scores, word_scores, strict=True
    ):
        similarity = Similarity(sentence=sentence_score, word=word_score)
        if len(new_sentence.tokens) != len(current.tokens):
            rejections[Rejection.WORD_COUNT_CHANGED] += 1
            continue
        candidate = new_sentence.tokens[hard_word.position]
        reason = candidate_is_acceptable(
            hard_word.token, candidate, similarity, tools.whitelist
        )
        if reason is None:
            return new_sentence
        rejections[reason] += 1
    return None


# --- Step 4: the whole sentence -------------------------------------------------------


def substitute_hard_words(
    sentence: AnalyzedSentence, tools: FallbackTools
) -> SubstitutionResult:
    """Replace each hard word with the best acceptable easy word, if any."""
    current = sentence
    changes = []
    remaining = []
    rejections: Counter[str] = Counter()
    hard_words = find_hard_words(sentence, tools.whitelist, tools.lemma_ranks)
    try:
        token_spans(sentence)
    except ValueError:
        # The analysis does not line up with the text; changing nothing is
        # the safe answer.
        lemmas = [word.token.lemma for word in hard_words]
        return SubstitutionResult(sentence.text, [], lemmas, Counter())
    for hard_word in hard_words:
        replaced = best_replacement(
            current, sentence.text, hard_word, tools, rejections
        )
        if replaced is None:
            remaining.append(hard_word.token.lemma)
            continue
        new_word = replaced.tokens[hard_word.position].surface
        changes.append(Change(hard_word.position, hard_word.token.surface, new_word))
        current = replaced
    return SubstitutionResult(current.text, changes, remaining, rejections)


# --- The real models ------------------------------------------------------------------


@functools.cache
def get_fill_mask():
    """Return the masked language model pipeline, loading it on first use."""
    from transformers import pipeline

    return pipeline(
        "fill-mask",
        model=MASKED_LM_MODEL,
        revision=MASKED_LM_REVISION,
        device=detect_device(),
    )


def masked_lm_candidates(masked_sentence: str, top_k: int) -> list[str]:
    """Return the masked language model's top_k words for the mask, best first."""
    fill_mask = get_fill_mask()
    text = masked_sentence.replace(MASK_PLACEHOLDER, fill_mask.tokenizer.mask_token)
    words = []
    for prediction in fill_mask(text, top_k=top_k):
        words.append(prediction["token_str"].strip())
    return words


def real_fallback_tools(whitelist: frozenset[str] | None = None) -> FallbackTools:
    """Return the fallback tools backed by the real models and data files."""
    from hebsimp.validator import labse_similarities

    return FallbackTools(
        analyze_function=lambda texts: analyze(texts, show_progress=False),
        propose_function=masked_lm_candidates,
        similarity_function=labse_similarities,
        whitelist=load_whitelist() if whitelist is None else whitelist,
        lemma_ranks=load_lemma_ranks(),
    )
