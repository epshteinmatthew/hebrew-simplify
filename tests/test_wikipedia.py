"""Tests for the per-article cap in wikipedia.iter_clean_sentences.

Articles are plain dicts here; the real ones come from the datasets library
but are read the same way.
"""

from hebsimp.config import FIXTURES_DIR
from hebsimp.wikipedia import iter_clean_sentences


def load_clean_sentence() -> str:
    """Return a smoke-test sentence that passes is_clean_sentence."""
    path = FIXTURES_DIR / "smoke_sentences.txt"
    return path.read_text(encoding="utf-8").splitlines()[1]


def make_article(article_id: str, sentence_count: int) -> dict:
    sentence = load_clean_sentence()
    return {
        "id": article_id,
        "title": article_id,
        "text": " ".join([sentence] * sentence_count),
    }


def test_cap_limits_sentences_per_article() -> None:
    articles = [make_article("a", 5), make_article("b", 1), make_article("c", 4)]
    ids = [
        sentence.article_id
        for sentence in iter_clean_sentences(articles, max_per_article=3)
    ]
    assert ids == ["a", "a", "a", "b", "c", "c", "c"]


def test_short_lines_do_not_count_toward_the_cap() -> None:
    sentence = load_clean_sentence()
    article = {
        "id": "a",
        "title": "a",
        "text": "Heading\n" + sentence + "\nshort.\n" + sentence,
    }
    found = list(iter_clean_sentences([article], max_per_article=2))
    assert len(found) == 2
