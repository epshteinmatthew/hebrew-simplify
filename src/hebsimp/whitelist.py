"""Build and load the lemma whitelist: the content words counted as "simple".

The whitelist is the WHITELIST_SIZE most frequent content-word lemmas in a
sample of Hebrew Wikipedia. A simplification may only use content words on
it (names excepted). Function words are never checked, so they are not on it.
Terms (lemma, content word, proper noun) are defined in docs/GLOSSARY.md.

Example:
    count_content_lemmas([<sentence meaning "the children went to school">])
    ->  Counter({<child>: 1, <house>: 1, <book>: 1, ...})
    load_whitelist()  ->  frozenset of 3,000 lemmas

Sentence analysis is the slow part, so it is cached to disk in chunks
(data/whitelist_analysis.jsonl) and a rerun continues where it stopped.
"""

import functools
import random
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

from hebsimp.analyzer import analyze
from hebsimp.config import ANALYSIS_CHUNK_SIZE, CONTENT_WORD_TAGS, DATA_DIR
from hebsimp.hebrew_text import is_hebrew_letter
from hebsimp.jsonl_io import append_jsonl_many, read_jsonl, write_lines_atomic
from hebsimp.records import AnalyzedSentence, Token, analyzed_sentence_from_dict
from hebsimp.wikipedia import WikiSentence

WHITELIST_PATH = DATA_DIR / "whitelist.txt"
LEMMA_COUNTS_PATH = DATA_DIR / "lemma_counts.tsv"
ANALYSIS_CACHE_PATH = DATA_DIR / "whitelist_analysis.jsonl"


def is_content_word(token: Token) -> bool:
    """Return True for nouns, verbs, adjectives and adverbs that are not names."""
    return token.pos in CONTENT_WORD_TAGS and not token.is_proper_noun


def is_all_hebrew_letters(text: str) -> bool:
    """Return True when every character of text is a Hebrew letter."""
    return all(is_hebrew_letter(character) for character in text)


def countable_lemma(token: Token) -> str | None:
    """Return the token's lemma if it is a checkable content lemma, else None.

    Skipped: function words, proper nouns, missing lemmas, lemmas with any
    non-Hebrew character (digits, Latin, the geresh mark), single letters.
    """
    if not is_content_word(token):
        return None
    if token.lemma is None:
        return None
    if len(token.lemma) < 2:
        return None
    if not is_all_hebrew_letters(token.lemma):
        return None
    return token.lemma


def count_content_lemmas(sentences: Iterable[AnalyzedSentence]) -> Counter[str]:
    """Return how often each countable content lemma occurs."""
    counts: Counter[str] = Counter()
    for sentence in sentences:
        for token in sentence.tokens:
            lemma = countable_lemma(token)
            if lemma is not None:
                counts[lemma] += 1
    return counts


def ranked_lemmas(counts: Counter[str]) -> list[tuple[str, int]]:
    """Return (lemma, count) pairs, most frequent first, ties by lemma."""
    return sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))


def write_lemma_counts(counts: Counter[str], path: Path, force: bool) -> None:
    """Write rank, lemma and count as a tab-separated file with a header."""
    lines = ["rank\tlemma\tcount\n"]
    for rank, (lemma, count) in enumerate(ranked_lemmas(counts), start=1):
        lines.append(f"{rank}\t{lemma}\t{count}\n")
    write_lines_atomic(path, lines, force)


def write_whitelist(counts: Counter[str], size: int, path: Path, force: bool) -> None:
    """Write the size most frequent lemmas, one per line."""
    lines = []
    for lemma, _count in ranked_lemmas(counts)[:size]:
        lines.append(lemma + "\n")
    write_lines_atomic(path, lines, force)


@functools.cache
def load_whitelist(path: Path = WHITELIST_PATH) -> frozenset[str]:
    """Return the whitelist lemmas, read once per process."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run scripts/01_build_whitelist.py first."
        )
    lines = path.read_text(encoding="utf-8").splitlines()
    return frozenset(line.strip() for line in lines if line.strip())


@functools.cache
def load_lemma_ranks(path: Path = LEMMA_COUNTS_PATH) -> dict[str, int]:
    """Return lemma -> 1-based frequency rank from lemma_counts.tsv."""
    if not path.exists():
        return {}
    ranks: dict[str, int] = {}
    for line in path.read_text(encoding="utf-8").splitlines()[1:]:
        parts = line.split("\t")
        if len(parts) >= 2 and parts[0].isdigit():
            ranks[parts[1].strip()] = int(parts[0])
    return ranks


@functools.cache
def load_top_whitelist(
    size: int,
    counts_path: Path = LEMMA_COUNTS_PATH,
    fallback_path: Path = WHITELIST_PATH,
) -> frozenset[str]:
    """Return the top size ranked lemmas, falling back to whitelist.txt if absent."""
    ranks = load_lemma_ranks(counts_path)
    if not ranks:
        return load_whitelist(fallback_path)
    return frozenset(lemma for lemma, rank in ranks.items() if rank <= size)


# --- Sampling and cached analysis -------------------------------------------


def sample_sentence_texts(sentences: Iterable[WikiSentence], count: int) -> list[str]:
    """Return the first count sentence texts."""
    texts = []
    for sentence in islice(sentences, count):
        texts.append(sentence.text)
    if len(texts) < count:
        print(f"Warning: Wikipedia gave only {len(texts)} clean sentences.")
    return texts


def load_cached_analysis(path: Path) -> list[AnalyzedSentence]:
    """Return the sentences analyzed so far, or an empty list."""
    if not path.exists():
        return []
    cached = []
    for data in read_jsonl(path):
        cached.append(analyzed_sentence_from_dict(data))
    return cached


def check_cache_matches_sample(
    cached: list[AnalyzedSentence], texts: list[str]
) -> None:
    """Fail if the cache holds sentences other than the start of this sample."""
    for index, sentence in enumerate(cached):
        if index >= len(texts) or sentence.text != texts[index]:
            raise RuntimeError(
                f"{ANALYSIS_CACHE_PATH} was built from a different sample "
                f"(mismatch at sentence {index}). Delete it, or pass --force."
            )


def analyze_with_cache(texts: list[str], cache_path: Path) -> list[AnalyzedSentence]:
    """Analyze texts in chunks, appending each chunk to the cache as it finishes."""
    analyzed = load_cached_analysis(cache_path)
    check_cache_matches_sample(analyzed, texts)
    if analyzed:
        print(f"Resuming: {len(analyzed):,} of {len(texts):,} already analyzed.")
    for start in range(len(analyzed), len(texts), ANALYSIS_CHUNK_SIZE):
        chunk = texts[start : start + ANALYSIS_CHUNK_SIZE]
        chunk_results = analyze(chunk)
        append_jsonl_many(cache_path, chunk_results)
        analyzed.extend(chunk_results)
        print(f"Analyzed {len(analyzed):,} / {len(texts):,}")
    return analyzed


# --- Report numbers -----------------------------------------------------------


@dataclass(frozen=True)
class CoverageStats:
    """How well the whitelist covers the content words of the sample."""

    # Content words that are not names.
    content_tokens: int
    # Content words the analyzer gave no lemma for; neither counted nor checked.
    blank_lemma_tokens: int
    # Content words with a countable lemma (see countable_lemma).
    countable_tokens: int
    # Countable content words whose lemma is on the whitelist.
    covered_tokens: int

    @property
    def covered_share(self) -> float:
        return self.covered_tokens / self.countable_tokens

    @property
    def blank_share(self) -> float:
        return self.blank_lemma_tokens / self.content_tokens


def measure_coverage(
    sentences: Iterable[AnalyzedSentence], whitelist: frozenset[str]
) -> CoverageStats:
    """Return content-word token counts: all, lemma-less, countable, covered."""
    content_tokens = 0
    blank_lemma_tokens = 0
    countable_tokens = 0
    covered_tokens = 0
    for sentence in sentences:
        for token in sentence.tokens:
            if not is_content_word(token):
                continue
            content_tokens += 1
            if token.lemma is None:
                blank_lemma_tokens += 1
            lemma = countable_lemma(token)
            if lemma is None:
                continue
            countable_tokens += 1
            if lemma in whitelist:
                covered_tokens += 1
    return CoverageStats(
        content_tokens, blank_lemma_tokens, countable_tokens, covered_tokens
    )


def pick_random(items: list, count: int, seed: int) -> list:
    """Return count items chosen without replacement by a seeded generator."""
    generator = random.Random(seed)
    return generator.sample(items, min(count, len(items)))
