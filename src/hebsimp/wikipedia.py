"""Read Hebrew Wikipedia in a seeded shuffled order, as clean sentences.

Used by Step 1 (whitelist sample) and Step 2 (source sentences). The two
steps pass different seed offsets so they see articles in different orders
and do not draw the same sentences.

The full dump (about 1 GB) is downloaded once into the Hugging Face cache and
shuffled exactly, rather than streamed, so the order depends only on the
seed and not on network timing.

Example:
    articles = load_shuffled_articles(seed_offset=0)
    next(iter_clean_sentences(articles))
    ->  WikiSentence(article_id="...", article_title="...", text="...")
"""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from datasets import Dataset, load_dataset

from hebsimp.config import (
    MAX_SENTENCES_PER_ARTICLE,
    RANDOM_SEED,
    WIKIPEDIA_CONFIG,
    WIKIPEDIA_DATASET,
    WIKIPEDIA_REVISION,
)
from hebsimp.hebrew_text import is_clean_sentence, split_sentences


@dataclass(frozen=True)
class WikiSentence:
    """A sentence and the article it came from."""

    article_id: str
    article_title: str
    text: str


def load_shuffled_articles(seed_offset: int) -> Dataset:
    """Return all Hebrew Wikipedia articles, shuffled with RANDOM_SEED + offset."""
    articles = load_dataset(
        WIKIPEDIA_DATASET,
        WIKIPEDIA_CONFIG,
        revision=WIKIPEDIA_REVISION,
        split="train",
    )
    return articles.shuffle(seed=RANDOM_SEED + seed_offset)


def iter_article_sentences(article: dict) -> Iterator[str]:
    """Yield every sentence of one article, paragraph by paragraph."""
    # Wikipedia text puts each paragraph, heading and list item on its own
    # line, so a line is never part of a longer sentence.
    for paragraph in article["text"].split("\n"):
        yield from split_sentences(paragraph)


def iter_clean_sentences(
    articles: Iterable[dict], max_per_article: int = MAX_SENTENCES_PER_ARTICLE
) -> Iterator[WikiSentence]:
    """Yield sentences passing is_clean_sentence, at most max_per_article each.

    The cap spreads the sample over many articles, so a few long articles
    on one topic cannot dominate word counts.
    """
    for article in articles:
        taken = 0
        for sentence in iter_article_sentences(article):
            if taken == max_per_article:
                break
            if not is_clean_sentence(sentence):
                continue
            taken += 1
            yield WikiSentence(
                article_id=article["id"],
                article_title=article["title"],
                text=sentence,
            )
