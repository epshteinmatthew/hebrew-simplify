"""Track 2 helpers: open-weight Hebrew news corpus collection, prompting, and filtering.

Builds a mixed news + Wikipedia source set with adjacent-sentence context
(`prev_context`) so an open-weight teacher model on Vast.ai never turns named
entities into ungrounded pronouns, then filters generated pairs strictly with
anti-omission checks and formats SFT examples for DictaLM-3.0-1.7B-Instruct.
"""

import hashlib
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from hebsimp.config import (
    MAX_SENTENCES_PER_ARTICLE,
    NEWS_WHITELIST_SIZE,
    PROMPTS_DIR,
    RANDOM_SEED,
    REHEARSAL,
)
from hebsimp.hebrew_text import (
    count_words,
    is_clean_sentence,
    normalize_for_dedup,
    split_sentences,
)
from hebsimp.jsonl_io import read_jsonl
from hebsimp.splits import split_for_article
from hebsimp.validator import (
    THIRD_PERSON_SUBJECT_PRONOUNS,
    ValidationProfile,
    profile_by_name,
)
from hebsimp.whitelist import load_top_whitelist

NEWS_SYSTEM_PROMPT_PATH = PROMPTS_DIR / "news_system.md"
NEWS_MAX_SENTENCES_PER_ARTICLE = MAX_SENTENCES_PER_ARTICLE + 2


@dataclass(frozen=True)
class NewsArticle:
    """One raw Hebrew news article before sentence splitting."""

    article_id: str
    title: str
    text: str
    origin: str = "hf"


def load_news_system_prompt(path: Path = NEWS_SYSTEM_PROMPT_PATH) -> str:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found.")
    return path.read_text(encoding="utf-8").strip()


def load_local_news_articles(raw_dir: Path) -> list[NewsArticle]:
    """Read raw .txt/.md articles from raw_dir (first line optional title)."""
    if not raw_dir.exists():
        return []
    articles = []
    for path in sorted(raw_dir.glob("*.txt")):
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        title = lines[0] if lines else path.stem
        body = "\n".join(lines[1:]) if len(lines) > 1 else text
        articles.append(
            NewsArticle(
                article_id=f"local-{path.stem}",
                title=title,
                text=body,
                origin="local",
            )
        )
    return articles


def extract_text_field(row: dict) -> tuple[str, str]:
    """Extract (title, body) across common HF Hebrew news dataset schemas."""
    title = str(row.get("title") or row.get("headline") or "").strip()
    for key in ("article", "text", "body", "content", "document"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return title, value.strip()
    return title, ""


def iter_hf_news_articles(dataset_name: str, limit: int) -> list[NewsArticle]:
    """Load up to limit articles from a Hugging Face Hebrew news dataset."""
    from datasets import load_dataset

    dataset = load_dataset(dataset_name, split="train")
    articles: list[NewsArticle] = []
    for index, row in enumerate(dataset):
        title, body = extract_text_field(row)
        if not body:
            continue
        digest = hashlib.sha1(f"{dataset_name}:{index}:{title}".encode()).hexdigest()[
            :12
        ]
        articles.append(
            NewsArticle(
                article_id=f"hf-{digest}",
                title=title,
                text=body,
                origin=dataset_name,
            )
        )
        if len(articles) >= limit:
            break
    return articles


def dedup_key(text: str) -> str:
    return hashlib.sha1(normalize_for_dedup(text).encode("utf-8")).hexdigest()


def split_article_to_sources(
    article: NewsArticle,
    seen: set[str],
    max_per_article: int = NEWS_MAX_SENTENCES_PER_ARTICLE,
) -> list[dict]:
    """Split one article into clean source dicts, keeping prev_context."""
    records: list[dict] = []
    sentences: list[str] = []
    for paragraph in article.text.splitlines():
        paragraph = paragraph.strip()
        if paragraph:
            sentences.extend(split_sentences(paragraph))

    split_name = split_for_article(article.article_id)
    for index, sentence in enumerate(sentences):
        if len(records) >= max_per_article:
            break
        if not is_clean_sentence(sentence):
            continue
        key = dedup_key(sentence)
        if key in seen:
            continue
        seen.add(key)
        prev_context = sentences[index - 1] if index > 0 else ""
        records.append(
            {
                "article_id": article.article_id,
                "article_title": article.title,
                "source": sentence,
                "prev_context": prev_context,
                "n_words": count_words(sentence),
                "split": split_name,
                "domain": "news",
                "origin": article.origin,
            }
        )
    return records


def collect_news_sources(
    articles: list[NewsArticle],
    wiki_sources_path: Path | None,
    news_limit: int,
    wiki_limit: int,
    seed: int = RANDOM_SEED,
) -> tuple[list[dict], Counter[str]]:
    """Collect deduplicated news sentences and mix with existing wiki sources."""
    seen: set[str] = set()
    counts: Counter[str] = Counter()
    news_records: list[dict] = []

    shuffled = list(articles)
    random.Random(seed).shuffle(shuffled)
    for article in shuffled:
        counts["articles"] += 1
        extracted = split_article_to_sources(article, seen)
        news_records.extend(extracted)
        counts["news_kept"] += len(extracted)
        if len(news_records) >= news_limit:
            news_records = news_records[:news_limit]
            break

    wiki_records: list[dict] = []
    if wiki_limit > 0 and wiki_sources_path is not None and wiki_sources_path.exists():
        all_wiki = read_jsonl(wiki_sources_path)
        random.Random(seed + 1).shuffle(all_wiki)
        for row in all_wiki:
            key = dedup_key(row["text"])
            if key in seen:
                continue
            seen.add(key)
            wiki_records.append(
                {
                    "article_id": row["article_id"],
                    "article_title": row.get("article_title", ""),
                    "source": row["text"],
                    "prev_context": "",
                    "n_words": row["n_words"],
                    "split": row["split"],
                    "domain": "wiki",
                    "origin": "wikipedia",
                }
            )
            if len(wiki_records) >= wiki_limit:
                break
        counts["wiki_kept"] = len(wiki_records)

    combined = news_records + wiki_records
    random.Random(seed + 2).shuffle(combined)
    numbered = []
    for idx, record in enumerate(combined, start=1):
        numbered.append({"id": f"news-{idx:06d}", **record})
    return numbered, counts


def starts_with_pronoun(sentence: str) -> bool:
    parts = sentence.strip().split(maxsplit=1)
    if not parts:
        return False
    first = parts[0].strip("\"'.,:;!?()-־–—")
    return first in THIRD_PERSON_SUBJECT_PRONOUNS


def build_teacher_user_message(
    source: str,
    prev_context: str = "",
    level: str = "a2",
) -> str:
    """Format the open-weight teacher prompt for one sentence (with pronoun context)."""
    ctx = prev_context.strip()
    if ctx and starts_with_pronoun(source):
        return (
            f"<level>{level}</level>\n"
            f"<context>{ctx}</context>\n"
            f"<sentence>{source.strip()}</sentence>"
        )
    return f"<level>{level}</level>\n<sentence>{source.strip()}</sentence>"


def training_filter_profiles() -> dict[str, ValidationProfile]:
    """Return strict-fact validation profiles keyed by training/API level."""
    # Allow noun-to-verb paraphrases across rungs while keeping similarity, tense,
    # names, numbers, and verb integrity strict.
    a1 = profile_by_name("a1")
    a2 = profile_by_name("a2")
    b1 = profile_by_name("b1")
    b2 = profile_by_name("b2")
    c1 = profile_by_name("c1")
    return {
        "a1": ValidationProfile(
            **{
                **a1.__dict__,
                "whitelist": b1.whitelist,
                "max_words": 15,
                "allow_kept_source_lemmas": True,
                "check_offlist": True,
            }
        ),
        "a2": ValidationProfile(
            **{
                **a2.__dict__,
                "whitelist": b1.whitelist,
                "max_words": 19,
                "allow_kept_source_lemmas": True,
                "check_offlist": True,
            }
        ),
        "b1": ValidationProfile(
            **{
                **b1.__dict__,
                "max_words": 24,
                "allow_kept_source_lemmas": True,
                "require_simplification_progress": False,
                "min_noun_retention": 0.30,
                "max_subclauses_per_sent": 2,
                "max_smixut_per_sent": 3,
                "forbid_literary_register": True,
            }
        ),
        "b2": ValidationProfile(
            **{**b2.__dict__, "max_words": 32, "min_noun_retention": 0.35}
        ),
        "c1": ValidationProfile(
            **{**c1.__dict__, "max_words": 42, "min_noun_retention": 0.65}
        ),
        "intermediate": news_training_filter_profile(),
        "beginner": profile_by_name("beginner"),
        "light": profile_by_name("light"),
    }


def news_training_filter_profile(
    whitelist: frozenset[str] | None = None,
) -> ValidationProfile:
    """Strict training filter: anti-omission + zero kept off-list loophole."""
    active_whitelist = (
        load_top_whitelist(NEWS_WHITELIST_SIZE) if whitelist is None else whitelist
    )
    return ValidationProfile(
        name="news_train_filter",
        whitelist=active_whitelist,
        max_words=20,
        max_sentences=3,
        min_length_ratio=0.70,
        max_length_ratio=1.30,
        min_similarity=0.78,
        max_kept_source_nouns=0,
        require_simplification_progress=False,
        forbid_new_pronouns=True,
        min_noun_retention=0.75,
        forbid_tense_shift=True,
    )


STUDENT_SYSTEM_PROMPT = (
    "You rewrite Hebrew sentences in simple, clear Hebrew while keeping "
    "every fact, entity, name, and number."
)


def format_student_user_message(source: str, level: str = "intermediate") -> str:
    """Format the exact user prompt seen by the SFT student model."""
    return f"<level>{level}</level>\n<sentence>{source.strip()}</sentence>"


def format_unpack_user_message(
    source: str,
    level: str = "a2",
    prev_context: str = "",
) -> str:
    """Format the student prompt for Pass 2+ sentence unpacking."""
    ctx = prev_context.strip()
    if ctx and starts_with_pronoun(source):
        return (
            f"<task>unpack</task>\n"
            f"<level>{level}</level>\n"
            f"<context>{ctx}</context>\n"
            f"<sentence>{source.strip()}</sentence>"
        )
    return (
        f"<task>unpack</task>\n"
        f"<level>{level}</level>\n"
        f"<sentence>{source.strip()}</sentence>"
    )


def format_word_user_message(
    word: str,
    context: str = "",
    level: str = "a2",
) -> str:
    """Format the student prompt for 1-word contextual circumlocution."""
    ctx = context.strip() or word.strip()
    return (
        f"<task>word</task>\n"
        f"<level>{level}</level>\n"
        f"<sentence>{ctx}</sentence>\n"
        f"<target>{word.strip()}</target>"
    )


def format_student_sft_messages(
    source: str,
    target: str,
    level: str = "intermediate",
    system_prompt: str | None = None,
) -> list[dict[str, str]]:
    """Format one training pair as chat messages for DictaLM-3.0-1.7B-Instruct."""
    sys_prompt = system_prompt or STUDENT_SYSTEM_PROMPT
    user = format_student_user_message(source, level=level)
    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user},
        {"role": "assistant", "content": target.strip()},
    ]


def format_multitask_sft_messages(
    row: dict,
    system_prompt: str | None = None,
) -> list[dict[str, str]]:
    """Format simplify, unpack, or word training rows into student SFT messages."""
    task = str(row.get("task", "simplify")).strip().lower()
    level = str(row.get("level", "intermediate")).strip().lower()
    sys_prompt = system_prompt or STUDENT_SYSTEM_PROMPT
    if task == "unpack":
        user = format_unpack_user_message(
            row["source"],
            level=level,
            prev_context=str(row.get("prev_context", "")),
        )
        assistant = str(row["output"]).strip()
    elif task == "word":
        user = format_word_user_message(
            row["target"],
            context=str(row.get("sentence", row.get("source", ""))),
            level=level,
        )
        assistant = str(
            row.get("output")
            or f"החלפה: {row['replace'].strip()}\nהסבר: {row['gloss'].strip()}"
        ).strip()
    else:
        user = format_student_user_message(row["source"], level=level)
        assistant = str(row["output"]).strip()
    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user},
        {"role": "assistant", "content": assistant},
    ]


def balance_multitask_rows(
    rows: list[dict],
    *,
    max_per_bucket: int | None = None,
    min_per_bucket: int | None = None,
    max_repeat: int = 3,
    seed: int = RANDOM_SEED,
) -> list[dict]:
    """Balance (task, level) buckets via ceiling cap and bounded upsampling."""
    by_bucket: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        key = (
            str(row.get("task", "simplify")).lower(),
            str(row.get("level", "intermediate")).lower(),
        )
        by_bucket.setdefault(key, []).append(row)

    rng = random.Random(seed)
    balanced: list[dict] = []
    for key in sorted(by_bucket):
        items = list(by_bucket[key])
        rng.shuffle(items)
        if max_per_bucket and len(items) > max_per_bucket:
            items = items[:max_per_bucket]
        elif min_per_bucket and 0 < len(items) < min_per_bucket:
            cap = min(min_per_bucket, len(items) * max(1, max_repeat))
            expanded = list(items)
            idx = 0
            while len(expanded) < cap:
                expanded.append(items[idx % len(items)])
                idx += 1
            items = expanded
        balanced.extend(items)
    rng.shuffle(balanced)
    return balanced


def rehearsal_news_articles() -> list[NewsArticle]:
    """Tiny offline news-style articles for --rehearsal and tests."""
    from hebsimp.config import FIXTURES_DIR

    sample = (FIXTURES_DIR / "smoke_sentences.txt").read_text(encoding="utf-8")
    body = sample.strip()
    if REHEARSAL:
        return [
            NewsArticle("reh-news-1", "Sample 1", body, origin="rehearsal"),
            NewsArticle("reh-news-2", "Sample 2", body, origin="rehearsal"),
        ]
    return [NewsArticle("reh-news-1", "Sample 1", body, origin="rehearsal")]
