"""Step 5: assign each article to train, dev or test by a stable hash.

The split depends only on the article id, so all sentences of an article
share a split, and adding data later never moves an article.

Example:
    split_for("12345")  ->  "train"   (the same answer on every run)
"""

import hashlib

from hebsimp.config import SPLIT_PERCENTS

HASH_BUCKETS = 100


def hash_bucket(article_id: str) -> int:
    """Return a number 0-99 that depends only on article_id."""
    digest = hashlib.sha256(article_id.encode("utf-8")).hexdigest()
    return int(digest, 16) % HASH_BUCKETS


def split_for(article_id: str) -> str:
    """Return the name of the split the article belongs to."""
    bucket = hash_bucket(article_id)
    upper = 0
    for name, percent in SPLIT_PERCENTS:
        upper += percent
        if bucket < upper:
            return name
    raise ValueError(f"SPLIT_PERCENTS must add up to {HASH_BUCKETS}.")


def split_pairs(pairs: list[dict]) -> dict[str, list[dict]]:
    """Return the pairs grouped by split, in the SPLIT_PERCENTS order."""
    groups: dict[str, list[dict]] = {name: [] for name, _percent in SPLIT_PERCENTS}
    for pair in pairs:
        groups[split_for(pair["article_id"])].append(pair)
    return groups
