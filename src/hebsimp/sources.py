"""Collect the Step 2 source sentences: clean Wikipedia sentences to simplify.

Articles are read in a seeded order (a different offset from Step 1). Each
sentence goes through cheap text filters first, then the slow analyzer, and
is kept only if it needs simplifying and its length bucket is not yet full:

    sentences -> clean -> per-article cap -> not a duplicate
              -> bucket still open -> needs simplifying -> kept

Every stage is counted in the funnel for the report. A bucket that runs out
of Wikipedia is left short; it is never topped up from another bucket.

Example:
    state = collect_sources(articles, per_bucket=10_000)
    state.records[0]
    ->  SourceSentence(id="he-000001", article_id="...", text="...",
                       n_words=17, offlist_lemmas=["...", "..."], ...)

Progress is checkpointed after each analyzed chunk, so an interrupted run
resumes where it stopped.
"""

import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path

from hebsimp.analyzer import analyze
from hebsimp.config import (
    ANALYSIS_CHUNK_SIZE,
    DATA_DIR,
    LENGTH_BUCKETS,
    MAX_SENTENCES_PER_ARTICLE,
    REPORTS_DIR,
    SIMPLE_MAX_WORDS_PER_SENTENCE,
)
from hebsimp.hebrew_text import count_words, is_clean_sentence, normalize_for_dedup
from hebsimp.jsonl_io import to_json_dict, write_lines_atomic
from hebsimp.records import AnalyzedSentence, SourceSentence
from hebsimp.splits import split_for_article
from hebsimp.validator import AnalyzeFunction, needs_simplifying, offlist_lemmas
from hebsimp.whitelist import load_whitelist, pick_random
from hebsimp.wikipedia import iter_article_sentences

SOURCES_PATH = DATA_DIR / "sources.jsonl"
SOURCES_REVIEW_PATH = REPORTS_DIR / "sources_review.csv"
GOLD_SOURCES_PATH = DATA_DIR / "gold_sources.csv"
GOLD_HEADER = ["id", "article_title", "source", "simple"]
CHECKPOINT_PATH = DATA_DIR / "sources_checkpoint.json"

# Step 4 uses the id as the batch custom_id, which must match this.
ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")

# Funnel stages in order, with the label printed in the report.
FUNNEL_STAGES = (
    ("articles", "articles read"),
    ("sentences", "sentences in those articles"),
    ("clean", "pass is_clean_sentence"),
    ("capped", "within the per-article cap"),
    ("unique", "not a duplicate"),
    ("bucket_open", "length bucket not yet full (analyzed)"),
    ("needs_simplifying", "need simplifying"),
    ("kept", "kept"),
)


@dataclass(frozen=True)
class Candidate:
    """A sentence that passed the text filters and is waiting for analysis."""

    article_id: str
    article_title: str
    text: str
    n_words: int


@dataclass(frozen=True)
class CollectionState:
    """Everything a run has done so far; the containers grow as it runs."""

    funnel: Counter[str] = field(default_factory=Counter)
    # SHA-1 of each normalized sentence that passed the cap, for dedup.
    seen: set[str] = field(default_factory=set)
    records: list[SourceSentence] = field(default_factory=list)


# --- Buckets and ids ------------------------------------------------------------


def bucket_index(n_words: int) -> int | None:
    """Return the index of the LENGTH_BUCKETS range holding n_words, or None."""
    for index, (low, high) in enumerate(LENGTH_BUCKETS):
        if low <= n_words <= high:
            return index
    return None


def bucket_counts(records: list[SourceSentence]) -> list[int]:
    """Return how many records fall in each length bucket."""
    counts = [0] * len(LENGTH_BUCKETS)
    for record in records:
        counts[bucket_index(record.n_words)] += 1
    return counts


def make_id(number: int) -> str:
    """Return the id of the number-th kept sentence: 1 -> "he-000001"."""
    source_id = f"he-{number:06d}"
    if not ID_PATTERN.match(source_id):
        raise ValueError(f"Id {source_id!r} is not a valid batch custom_id.")
    return source_id


def dedup_key(text: str) -> str:
    """Return a short fixed-length key for the normalized text."""
    return hashlib.sha1(normalize_for_dedup(text).encode("utf-8")).hexdigest()


# --- Cheap filters --------------------------------------------------------------


def iter_capped_clean(article: dict, state: CollectionState) -> Iterator[str]:
    """Yield the article's first MAX_SENTENCES_PER_ARTICLE clean sentences."""
    taken = 0
    # Reads the whole article even after the cap, so the funnel counts
    # every sentence and every clean one.
    for sentence in iter_article_sentences(article):
        state.funnel["sentences"] += 1
        if not is_clean_sentence(sentence):
            continue
        state.funnel["clean"] += 1
        if taken == MAX_SENTENCES_PER_ARTICLE:
            continue
        taken += 1
        state.funnel["capped"] += 1
        yield sentence


def is_new(sentence: str, state: CollectionState) -> bool:
    """Return True the first time a normalized sentence is seen, and record it."""
    key = dedup_key(sentence)
    if key in state.seen:
        return False
    state.seen.add(key)
    state.funnel["unique"] += 1
    return True


def iter_candidates(
    article: dict, state: CollectionState, open_buckets: set[int]
) -> Iterator[Candidate]:
    """Yield the article's sentences that pass every filter before analysis."""
    state.funnel["articles"] += 1
    for sentence in iter_capped_clean(article, state):
        if not is_new(sentence, state):
            continue
        n_words = count_words(sentence)
        if bucket_index(n_words) not in open_buckets:
            continue
        state.funnel["bucket_open"] += 1
        yield Candidate(article["id"], article["title"], sentence, n_words)


def open_bucket_set(state: CollectionState, per_bucket: int) -> set[int]:
    """Return the indexes of buckets with fewer than per_bucket records."""
    open_buckets = set()
    for index, count in enumerate(bucket_counts(state.records)):
        if count < per_bucket:
            open_buckets.add(index)
    return open_buckets


def gather_chunk(
    articles: Iterator[dict], state: CollectionState, per_bucket: int, size: int
) -> tuple[list[Candidate], bool]:
    """Read whole articles until size candidates are ready.

    Returns the candidates and whether the articles ran out. Chunks end on
    an article boundary, so a checkpoint can resume from an article count.
    """
    open_buckets = open_bucket_set(state, per_bucket)
    candidates: list[Candidate] = []
    while len(candidates) < size:
        article = next(articles, None)
        if article is None:
            return candidates, True
        candidates.extend(iter_candidates(article, state, open_buckets))
    return candidates, False


# --- Analysis and keeping -----------------------------------------------------


def keep_needed(
    candidates: list[Candidate],
    analyzed: list[AnalyzedSentence],
    state: CollectionState,
    per_bucket: int,
    whitelist: frozenset[str],
) -> None:
    """Add each candidate that needs simplifying, while its bucket has room."""
    counts = bucket_counts(state.records)
    for candidate, sentence in zip(candidates, analyzed, strict=True):
        if not needs_simplifying(sentence, whitelist):
            continue
        state.funnel["needs_simplifying"] += 1
        bucket = bucket_index(candidate.n_words)
        # A bucket can fill part-way through a chunk.
        if counts[bucket] >= per_bucket:
            continue
        counts[bucket] += 1
        state.funnel["kept"] += 1
        number = len(state.records) + 1
        state.records.append(to_record(candidate, sentence, number, whitelist))


def to_record(
    candidate: Candidate,
    sentence: AnalyzedSentence,
    number: int,
    whitelist: frozenset[str],
) -> SourceSentence:
    """Return the sources.jsonl record for the number-th kept candidate."""
    return SourceSentence(
        id=make_id(number),
        article_id=candidate.article_id,
        article_title=candidate.article_title,
        text=candidate.text,
        n_words=candidate.n_words,
        offlist_lemmas=offlist_lemmas(sentence, whitelist),
        split=split_for_article(candidate.article_id),
    )


# --- Checkpoint -----------------------------------------------------------------


def save_checkpoint(state: CollectionState, path: Path) -> None:
    """Write the whole state as one JSON file, replacing the previous one."""
    data = {
        "funnel": dict(state.funnel),
        "seen": sorted(state.seen),
        "records": [to_json_dict(record) for record in state.records],
    }
    write_lines_atomic(path, [json.dumps(data, ensure_ascii=False)], force=True)


def load_checkpoint(path: Path) -> CollectionState:
    """Return the saved state, or a fresh one when there is no checkpoint."""
    if not path.exists():
        return CollectionState()
    data = json.loads(path.read_text(encoding="utf-8"))
    records = []
    for record in data["records"]:
        records.append(SourceSentence(**record))
    return CollectionState(Counter(data["funnel"]), set(data["seen"]), records)


# --- The whole collection -----------------------------------------------------


def collect_sources(
    articles: Iterable[dict],
    per_bucket: int,
    analyze_function: AnalyzeFunction = analyze,
    whitelist: frozenset[str] | None = None,
    checkpoint_path: Path | None = None,
    chunk_size: int = ANALYSIS_CHUNK_SIZE,
) -> CollectionState:
    """Collect up to per_bucket sources per length bucket from the articles.

    With a checkpoint_path, resumes from it and saves after every chunk.
    """
    state = CollectionState()
    if checkpoint_path is not None:
        state = load_checkpoint(checkpoint_path)
    if whitelist is None:
        whitelist = load_whitelist()
    remaining = islice(iter(articles), state.funnel["articles"], None)
    exhausted = False
    while open_bucket_set(state, per_bucket) and not exhausted:
        candidates, exhausted = gather_chunk(remaining, state, per_bucket, chunk_size)
        if not candidates:
            break
        analyzed = analyze_function([candidate.text for candidate in candidates])
        keep_needed(candidates, analyzed, state, per_bucket, whitelist)
        if checkpoint_path is not None:
            save_checkpoint(state, checkpoint_path)
        print(f"Kept per bucket: {bucket_counts(state.records)}")
    return state


# --- Acceptance checks and review sample --------------------------------------


def find_problems(records: list[SourceSentence]) -> list[str]:
    """Return a description of every record that breaks the Step 2 rules.

    needs_simplifying is checked from the stored fields: a record needs it
    exactly when it is too long or has an off-list lemma.
    """
    problems = []
    ids: set[str] = set()
    keys: set[str] = set()
    for record in records:
        key = dedup_key(record.text)
        if record.id in ids or key in keys:
            problems.append(f"{record.id}: duplicate id or text")
        ids.add(record.id)
        keys.add(key)
        if not ID_PATTERN.match(record.id) or not is_clean_sentence(record.text):
            problems.append(f"{record.id}: bad id or not a clean sentence")
        too_long = record.n_words > SIMPLE_MAX_WORDS_PER_SENTENCE
        if not too_long and not record.offlist_lemmas:
            problems.append(f"{record.id}: does not need simplifying")
    return problems


def review_sample(
    records: list[SourceSentence], per_bucket: int, seed: int
) -> list[SourceSentence]:
    """Return per_bucket random records from each length bucket, by bucket."""
    sample = []
    for index in range(len(LENGTH_BUCKETS)):
        in_bucket = []
        for record in records:
            if bucket_index(record.n_words) == index:
                in_bucket.append(record)
        sample.extend(pick_random(in_bucket, per_bucket, seed))
    return sample


def review_row(record: SourceSentence) -> list:
    """Return one row of sources_review.csv."""
    return [
        record.id,
        record.n_words,
        record.article_title,
        record.text,
        ", ".join(record.offlist_lemmas),
    ]


REVIEW_HEADER = ["id", "n_words", "article_title", "text", "offlist_lemmas"]


def gold_rows(records: list[SourceSentence], size: int, seed: int) -> list[list]:
    """Return seeded test-split sources with an empty "simple" column.

    Matthew fills "simple" by hand; the evaluation uses filled rows for SARI.
    """
    test = [record for record in records if record.split == "test"]
    rows = []
    for record in sorted(pick_random(test, size, seed), key=lambda r: r.id):
        rows.append([record.id, record.article_title, record.text, ""])
    return rows


def checkpoint_for_extension(
    existing: list[SourceSentence], checkpoint_path: Path
) -> CollectionState:
    """Return the saved state with the existing records, ready to collect more.

    The records come from sources.jsonl (which has the split field), so the
    ids and texts already written are carried over untouched; new sources
    get the next ids.
    """
    state = load_checkpoint(checkpoint_path)
    saved_ids = [record.id for record in state.records]
    if saved_ids != [record.id for record in existing]:
        raise RuntimeError(
            f"{checkpoint_path} does not match {SOURCES_PATH}; cannot extend safely."
        )
    extended = CollectionState(state.funnel, state.seen, list(existing))
    save_checkpoint(extended, checkpoint_path)
    return extended
