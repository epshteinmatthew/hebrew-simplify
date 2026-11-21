"""Tests for Step 2 source collection, with made-up articles and a fake analyzer.

Sentences are built from the Hebrew words of tests/fixtures/smoke_sentences.txt,
so no Hebrew appears here. The fake analyzer gives every word a content
lemma, and the tests pass an empty whitelist, so every sentence needs
simplifying unless the test says otherwise.
"""

import pytest

from hebsimp.config import FIXTURES_DIR, LENGTH_BUCKETS, SOURCES_SEED_OFFSET
from hebsimp.records import AnalyzedSentence, Token
from hebsimp.sources import (
    bucket_counts,
    collect_sources,
    find_problems,
    load_checkpoint,
)
from hebsimp.whitelist import WHITELIST_PATH, is_all_hebrew_letters

EMPTY_WHITELIST: frozenset[str] = frozenset()


def load_words() -> list[str]:
    """Return the distinct all-Hebrew words of the smoke sentences, in order."""
    text = (FIXTURES_DIR / "smoke_sentences.txt").read_text(encoding="utf-8")
    words = []
    for word in text.replace(".", " ").replace(",", " ").split():
        if is_all_hebrew_letters(word) and len(word) > 1 and word not in words:
            words.append(word)
    return words


WORDS = load_words()


def make_sentence(start: int, n_words: int) -> str:
    """Return a clean sentence of n_words words; different starts differ."""
    words = []
    for offset in range(n_words):
        words.append(WORDS[(start + offset) % len(WORDS)])
    return " ".join(words) + "."


def make_article(article_id: int, sentences: list[str]) -> dict:
    return {
        "id": str(article_id),
        "title": str(article_id),
        "text": " ".join(sentences),
    }


def fake_analyze(texts: list[str]) -> list[AnalyzedSentence]:
    """Give each word a NOUN token whose lemma is the word itself."""
    analyzed = []
    for text in texts:
        tokens = []
        for word in text.rstrip(".").split():
            tokens.append(Token(word, word, "NOUN", False, {}))
        analyzed.append(AnalyzedSentence(text=text, tokens=tokens))
    return analyzed


def short_articles(count: int) -> list[dict]:
    """Return articles of one distinct 10-word sentence each (first bucket)."""
    return [make_article(index, [make_sentence(index, 10)]) for index in range(count)]


def collect(articles: list[dict], per_bucket: int, **options):
    return collect_sources(
        articles,
        per_bucket,
        analyze_function=fake_analyze,
        whitelist=EMPTY_WHITELIST,
        chunk_size=3,
        **options,
    )


def test_bucket_stops_at_per_bucket() -> None:
    state = collect(short_articles(20), per_bucket=5)
    assert bucket_counts(state.records) == [5, 0, 0]
    assert state.records[0].id == "he-000001"


def test_short_buckets_are_not_topped_up() -> None:
    # Only first-bucket sentences exist; the others stay empty.
    state = collect(short_articles(4), per_bucket=10)
    assert bucket_counts(state.records) == [4, 0, 0]


def test_duplicates_and_cap_are_filtered() -> None:
    sentence = make_sentence(0, 10)
    long_sentence = make_sentence(1, LENGTH_BUCKETS[2][0])
    articles = [
        make_article(1, [sentence, sentence]),
        make_article(2, [make_sentence(k, 20) for k in range(5)] + [long_sentence]),
    ]
    state = collect(articles, per_bucket=10)
    assert state.funnel["clean"] == 8
    # Article 2 is capped at 3 sentences, so the long one never arrives.
    assert state.funnel["capped"] == 5
    assert state.funnel["unique"] == 4
    assert bucket_counts(state.records) == [1, 3, 0]
    assert find_problems(state.records) == []


def test_sentence_that_needs_nothing_is_dropped() -> None:
    articles = short_articles(3)
    whitelist = frozenset(WORDS)
    state = collect_sources(
        articles, 10, analyze_function=fake_analyze, whitelist=whitelist
    )
    assert state.records == []
    assert state.funnel["bucket_open"] == 3


def test_interrupted_run_resumes_to_the_same_result(tmp_path) -> None:
    checkpoint = tmp_path / "checkpoint.json"
    articles = short_articles(12)
    expected = collect(articles, per_bucket=8).records

    calls = []

    def analyze_then_crash(texts: list[str]) -> list[AnalyzedSentence]:
        calls.append(texts)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return fake_analyze(texts)

    with pytest.raises(KeyboardInterrupt):
        collect_sources(
            articles,
            8,
            analyze_function=analyze_then_crash,
            whitelist=EMPTY_WHITELIST,
            checkpoint_path=checkpoint,
            chunk_size=3,
        )
    assert len(load_checkpoint(checkpoint).records) == 3
    resumed = collect(articles, per_bucket=8, checkpoint_path=checkpoint)
    assert resumed.records == expected


def test_find_problems_reports_a_duplicate() -> None:
    state = collect(short_articles(2), per_bucket=5)
    assert find_problems(state.records + state.records[:1]) != []


@pytest.mark.slow
@pytest.mark.skipif(
    not WHITELIST_PATH.exists(),
    reason="data/whitelist.txt not found. Run scripts/01_build_whitelist.py.",
)
def test_same_seed_gives_same_first_100_records() -> None:
    from hebsimp.wikipedia import load_shuffled_articles

    runs = []
    for _run in range(2):
        articles = load_shuffled_articles(SOURCES_SEED_OFFSET)
        state = collect_sources(articles, per_bucket=34, chunk_size=200)
        runs.append([(record.id, record.text) for record in state.records[:100]])
    assert len(runs[0]) == 100
    assert runs[0] == runs[1]
