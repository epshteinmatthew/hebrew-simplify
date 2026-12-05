"""Helpers for A1-C1 circumlocution & C1 source collection and filtering."""

from __future__ import annotations

import bz2
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from hebsimp.circumlocution import (
    _echoes_target,
    _strip_one_prefix,
    _trim_dictionary_chatter,
)
from hebsimp.hebrew_text import (
    count_words,
    fold_for_matching,
    hebrew_letter_ratio,
    is_hebrew_letter,
)
from hebsimp.news_pipeline import starts_with_pronoun
from hebsimp.records import AnalyzedSentence
from hebsimp.simplifier import UNKNOWN_LEMMA_RANK
from hebsimp.syntax import measure_syntax
from hebsimp.whitelist import countable_lemma

REDIRECT_RE = re.compile(r"^\s*#(?:הפניה|redirect)\s*\[\[([^\]|#]+)", re.IGNORECASE)
SECTION_HEADER_RE = re.compile(r"^={2,4}\s*([^=]+?)\s*={2,4}\s*$")
TEMPLATE_RE = re.compile(r"\{\{[^{}]*\}\}")
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
WIKILINK_PIPE_RE = re.compile(r"\[\[(?:[^|\]]*\|)([^\]]+)\]\]")
WIKILINK_PLAIN_RE = re.compile(r"\[\[([^\]]+)\]\]")
SENSE_PREFIX_RE = re.compile(r"^(?:[א-ת]\)|\d+\.)\s*")
JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.S)

STOP_WIKT_SECTIONS = frozenset(
    {
        "גיזרון",
        "תרגום",
        "תרגומים",
        "צירופים",
        "מילים נרדפות",
        "ניגודים",
        "קישורים חיצוניים",
        "ראו גם",
        "הערות שוליים",
        "נגזרות",
        "מידע נוסף",
    }
)

WORD_GLOSS_MAX_RANK: dict[str, int] = {
    "a1": 1_500,
    "a2": 2_500,
    "b1": 4_500,
    "b2": 8_000,
    "c1": 12_000,
}

CHATTER_PREFIXES = ("זה אומר", "מדובר ב", "הכוונה היא", "פירוש", "כינוי ל")


def strip_wikitext(raw: str) -> str:
    """Turn a Hebrew Wiktionary sense line into plain unpointed text."""
    text = HTML_COMMENT_RE.sub("", raw)
    for _ in range(5):
        updated = TEMPLATE_RE.sub("", text)
        if updated == text:
            break
        text = updated
    text = WIKILINK_PIPE_RE.sub(r"\1", text)
    text = WIKILINK_PLAIN_RE.sub(r"\1", text)
    text = text.replace("'''", "").replace("''", "")
    text = fold_for_matching(text)
    text = SENSE_PREFIX_RE.sub("", text.strip())
    return " ".join(text.split()).strip(" .:-;,")


def _is_hebrew_headword(title: str) -> bool:
    clean = fold_for_matching(title).strip()
    if len(clean) < 2:
        return False
    hebrew_chars = sum(1 for ch in clean if is_hebrew_letter(ch))
    return hebrew_chars >= 2 and all(
        is_hebrew_letter(ch) or ch in " -־'\"" for ch in clean
    )


def extract_wiktionary_senses(
    wikitext: str, max_senses: int = 3
) -> tuple[list[str], str | None]:
    """Return (cleaned Hebrew glosses, redirect_target_or_None) for one entry."""
    redirect_match = REDIRECT_RE.match(wikitext.lstrip())
    if redirect_match:
        target = fold_for_matching(redirect_match.group(1)).strip()
        return [], (target if _is_hebrew_headword(target) else None)

    senses: list[str] = []
    for raw_line in wikitext.splitlines():
        line = raw_line.strip()
        header = SECTION_HEADER_RE.match(line)
        if header:
            heading = fold_for_matching(header.group(1)).strip()
            if heading in STOP_WIKT_SECTIONS:
                if senses:
                    break
                continue
        if not line.startswith("#"):
            continue
        if line.startswith(("#*", "#:", "##")):
            continue
        cleaned = strip_wikitext(line[1:])
        if len(cleaned) < 4 or count_words(cleaned) < 2:
            continue
        if hebrew_letter_ratio(cleaned) < 0.7:
            continue
        if cleaned not in senses:
            senses.append(cleaned)
            if len(senses) >= max_senses:
                break
    return senses, None


def parse_wiktionary_dump(bz2_path: Path, max_senses: int = 3) -> dict[str, list[str]]:
    """Parse hewiktionary pages-articles.xml.bz2 into {lemma: [gloss, ...]}."""
    entries: dict[str, list[str]] = {}
    redirects: dict[str, str] = {}

    with bz2.open(bz2_path, "rb") as stream:
        for _event, elem in ET.iterparse(stream, events=("end",)):
            if not elem.tag.endswith("page"):
                continue
            ns = elem.findtext("{*}ns")
            title = elem.findtext("{*}title") or ""
            if ns == "0" and ":" not in title and _is_hebrew_headword(title):
                key = fold_for_matching(title).strip()
                text = elem.findtext("{*}revision/{*}text") or ""
                senses, target = extract_wiktionary_senses(text, max_senses=max_senses)
                if senses:
                    entries[key] = senses
                elif target:
                    redirects[key] = target
            elem.clear()

    for key, target in redirects.items():
        if key not in entries and target in entries:
            entries[key] = entries[target]
    return entries


def save_wiktionary_index(entries: dict[str, list[str]], path: Path) -> None:
    """Persist compact lemma -> glosses index as atomic JSONL."""
    from hebsimp.jsonl_io import write_jsonl_atomic

    rows = [
        {"lemma": lemma, "glosses": glosses}
        for lemma, glosses in sorted(entries.items())
    ]
    write_jsonl_atomic(path, rows, force=True)


def load_wiktionary_index(path: Path) -> dict[str, list[str]]:
    """Load saved wiktionary_he.jsonl into {lemma: [gloss, ...]}."""
    from hebsimp.jsonl_io import read_jsonl

    if not path.exists():
        return {}
    return {row["lemma"]: list(row["glosses"]) for row in read_jsonl(path)}


def word_levels_for_rank(rank: int) -> list[str]:
    """Choose which circumlocution levels make sense for a lemma's frequency rank."""
    if rank <= 2_000:
        return ["a1", "a2"]
    if rank <= 4_000:
        return ["a1", "a2", "b1"]
    return ["a1", "a2", "b1", "b2", "c1"]


def _rare_lemmas(
    analyzed: AnalyzedSentence,
    lemma_ranks: dict[str, int],
    min_rank: int,
) -> list[str]:
    found: list[str] = []
    for tok in analyzed.tokens:
        lemma = countable_lemma(tok)
        if lemma is None or lemma in found:
            continue
        if lemma_ranks.get(lemma, UNKNOWN_LEMMA_RANK) > min_rank:
            found.append(lemma)
    return found


def pick_c1_sources(
    source_rows: list[dict[str, Any]],
    analyzed_by_text: dict[str, AnalyzedSentence],
    lemma_ranks: dict[str, int],
    max_count: int = 1_200,
    exclude_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Select dense/long/rare-vocabulary news+wiki rows needing C1 simplification."""
    excluded = exclude_ids or set()
    candidates: list[tuple[tuple[int, int, int], dict[str, Any]]] = []
    for row in source_rows:
        if row["id"] in excluded:
            continue
        analyzed = analyzed_by_text.get(row["source"])
        if analyzed is None:
            continue
        n_words = count_words(row["source"])
        rare_c1 = _rare_lemmas(analyzed, lemma_ranks, min_rank=7_500)
        rare_b1 = _rare_lemmas(analyzed, lemma_ranks, min_rank=4_000)
        syn = measure_syntax(analyzed)
        syntax_density = (
            syn.subordinate_clauses + syn.smixut_count + syn.literary_register_count
        )
        if (
            n_words < 22
            and len(rare_c1) < 2
            and len(rare_b1) < 3
            and syntax_density < 3
        ):
            continue
        score = (
            1 if row.get("domain") == "news" else 0,
            len(rare_c1) * 3 + len(rare_b1) + syntax_density,
            n_words,
        )
        candidates.append((score, row))

    candidates.sort(key=lambda item: item[0], reverse=True)
    return [row for _score, row in candidates[:max_count]]


def pick_unpack_sources(
    source_rows: list[dict[str, Any]],
    analyzed_by_text: dict[str, AnalyzedSentence],
    lemma_ranks: dict[str, int],
    max_count: int = 1_500,
) -> list[dict[str, Any]]:
    """Select dense news/wiki sentences suited for Pass 2+ concept unpacking."""
    candidates: list[tuple[tuple[int, int, int], dict[str, Any]]] = []
    for row in source_rows:
        analyzed = analyzed_by_text.get(row["source"])
        if analyzed is None:
            continue
        n_words = count_words(row["source"])
        hard = _rare_lemmas(analyzed, lemma_ranks, min_rank=3_000)
        syn = measure_syntax(analyzed)
        syntax_density = (
            syn.subordinate_clauses
            + syn.smixut_count
            + syn.passive_total
            + syn.bound_clitic_count
            + syn.literary_register_count
        )
        if n_words < 16 and len(hard) < 2 and syntax_density < 2:
            continue
        enriched = {**row, "hard_words": hard[:8]}
        score = (
            1 if row.get("domain") == "news" else 0,
            len(hard) + syntax_density,
            n_words,
        )
        candidates.append((score, enriched))

    candidates.sort(key=lambda item: item[0], reverse=True)
    return [row for _score, row in candidates[:max_count]]


def pick_word_targets(
    source_rows: list[dict[str, Any]],
    analyzed_by_text: dict[str, AnalyzedSentence],
    lemma_ranks: dict[str, int],
    wiktionary_index: dict[str, list[str]],
    max_count: int = 3_000,
    max_per_lemma: int = 3,
    band_shares: tuple[float, float] = (0.20, 0.20),
) -> list[dict[str, Any]]:
    """Extract diverse (sentence, target, lemma, wiktionary_glosses) training items.

    Balances 1k-2k (a1,a2), 2k-4k (a1-b1), and 4k+ (a1-c1) vocabulary bands.
    """
    low_mid_pool: list[tuple[tuple[int, int, int], dict[str, Any]]] = []
    high_mid_pool: list[tuple[tuple[int, int, int], dict[str, Any]]] = []
    rare_pool: list[tuple[tuple[int, int, int], dict[str, Any]]] = []
    for row in source_rows:
        analyzed = analyzed_by_text.get(row["source"])
        if analyzed is None:
            continue
        seen_in_sentence: set[str] = set()
        for tok in analyzed.tokens:
            lemma = countable_lemma(tok)
            if lemma is None or lemma in seen_in_sentence:
                continue
            rank = lemma_ranks.get(lemma, UNKNOWN_LEMMA_RANK)
            if rank <= 1_000:
                continue
            surface = tok.surface.strip(".,:;!?\"'()-")
            bare = _strip_one_prefix(surface)
            if len(bare) < 3 or hebrew_letter_ratio(bare) < 1.0:
                continue
            seen_in_sentence.add(lemma)
            glosses = wiktionary_index.get(lemma) or wiktionary_index.get(bare) or []
            levels = word_levels_for_rank(rank)
            item = {
                "id": f"{row['id']}::{surface}",
                "source_id": row["id"],
                "article_id": row["article_id"],
                "split": row["split"],
                "domain": row.get("domain", "news"),
                "sentence": row["source"],
                "target": surface,
                "lemma": lemma,
                "pos": tok.pos,
                "rank": rank,
                "wiktionary": glosses[:2],
                "levels": levels,
            }
            if rank <= 2_000:
                score = (
                    1 if glosses else 0,
                    1 if row.get("domain") == "news" else 0,
                    rank,
                )
                low_mid_pool.append((score, item))
            elif rank <= 4_000:
                score = (
                    1 if glosses else 0,
                    1 if row.get("domain") == "news" else 0,
                    rank,
                )
                high_mid_pool.append((score, item))
            else:
                is_ranked = 1 if rank < UNKNOWN_LEMMA_RANK else 0
                score = (
                    1 if glosses else 0,
                    is_ranked,
                    1 if row.get("domain") == "news" else 0,
                )
                rare_pool.append((score, item))

    for pool in (low_mid_pool, high_mid_pool, rare_pool):
        pool.sort(key=lambda pair: pair[0], reverse=True)

    lemma_counts: Counter[str] = Counter()

    def _take(pool_slice, target_n: int, out: list[dict[str, Any]]) -> None:
        for _score, item in pool_slice:
            if len(out) >= target_n:
                break
            if lemma_counts[item["lemma"]] >= max_per_lemma:
                continue
            lemma_counts[item["lemma"]] += 1
            out.append(item)

    low_cap = int(max_count * band_shares[0])
    high_cap = low_cap + int(max_count * band_shares[1])
    kept: list[dict[str, Any]] = []
    _take(low_mid_pool, low_cap, kept)
    _take(high_mid_pool, high_cap, kept)
    _take(rare_pool, max_count, kept)
    if len(kept) < max_count:
        _take(high_mid_pool + low_mid_pool, max_count, kept)
    return kept


def build_circ_word_teacher_message(row: dict[str, Any]) -> str:
    """Format teacher user message for contrastive multi-level word circumlocution."""
    levels = ", ".join(row["levels"])
    parts = [
        f"<sentence>{row['sentence'].strip()}</sentence>",
        f"<target>{row['target'].strip()}</target>",
        f"<lemma>{row['lemma'].strip()}</lemma>",
    ]
    wikt = row.get("wiktionary") or []
    if wikt:
        parts.append(f"<wiktionary>{' ; '.join(wikt)}</wiktionary>")
    parts.append(f"<levels>{levels}</levels>")
    return "\n".join(parts)


def build_circ_unpack_teacher_message(row: dict[str, Any]) -> str:
    """Format teacher user message for contrastive multi-level sentence unpacking."""
    levels = ", ".join(row.get("levels") or ("a1", "a2", "b1", "b2", "c1"))
    hard = ", ".join(row.get("hard_words") or ()) or "ללא"
    ctx = str(row.get("prev_context", "")).strip()
    parts: list[str] = []
    if ctx and starts_with_pronoun(row["source"]):
        parts.append(f"<context>{ctx}</context>")
    parts.extend(
        [
            f"<sentence>{row['source'].strip()}</sentence>",
            f"<hard_words>{hard}</hard_words>",
            f"<levels>{levels}</levels>",
        ]
    )
    return "\n".join(parts)


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    text = raw.strip()
    if "</think>" in text:
        text = text.split("</think>", 1)[1].strip()
    fence = JSON_FENCE_RE.search(text)
    if fence:
        text = fence.group(1)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        parsed = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def parse_circ_word_json(
    raw: str, expected_levels: Sequence[str]
) -> dict[str, tuple[str, str]]:
    """Parse {level: {'replace': ..., 'gloss': ...}} from teacher reply."""
    obj = _extract_json_object(raw)
    if obj is None:
        return {}
    out: dict[str, tuple[str, str]] = {}
    for lv in expected_levels:
        val = obj.get(lv)
        if not isinstance(val, dict):
            continue
        rep = str(val.get("replace") or "").strip()
        gloss = str(val.get("gloss") or "").strip()
        if rep and gloss:
            out[lv] = (rep, gloss)
    return out


def parse_circ_unpack_json(raw: str, expected_levels: Sequence[str]) -> dict[str, str]:
    """Parse {level: unpacked_sentence} from teacher reply."""
    obj = _extract_json_object(raw)
    if obj is None:
        return {}
    out: dict[str, str] = {}
    for lv in expected_levels:
        val = obj.get(lv)
        if isinstance(val, str) and val.strip():
            out[lv] = val.strip()
    return out


def splice_word_replacement(sentence: str, target: str, replacement: str) -> str:
    """Replace the first whole-token occurrence of target in sentence."""
    pattern = re.compile(rf"(?<!\S){re.escape(target)}(?=$|[\s.,:;!?\"'()-])")
    if pattern.search(sentence):
        return pattern.sub(replacement, sentence, count=1)
    return sentence.replace(target, replacement, 1)


def _strip_verb_prefix(word: str) -> str:
    for pref in ("להת", "הת", "מת", "ית", "נת", "והת", "שת", "שהת"):
        if word.startswith(pref) and len(word) - len(pref) >= 3:
            return word[len(pref) :]
    return _strip_one_prefix(word)


def _echoes_target_or_lemma(text: str, target: str, target_lemma: str = "") -> bool:
    if _echoes_target(text, target):
        return True
    if target_lemma and _echoes_target(text, target_lemma):
        return True
    # Catch Hitpael/verbal stems whose root follows הת-/מת- (e.g. התחייב -> חייב).
    stem_roots = {
        form[:3]
        for seed in (target, target_lemma)
        if seed
        for form in (
            _strip_verb_prefix(seed),
            _strip_verb_prefix(seed).replace("יי", "י"),
        )
        if len(form) >= 3
    }
    if not stem_roots:
        return False
    for raw_tok in text.split():
        tok = _strip_verb_prefix(raw_tok.strip(".,:;!?\"'()-"))
        tok_variants = {tok, tok.replace("יי", "י")}
        if any(len(v) >= 3 and v[:3] in stem_roots for v in tok_variants):
            return True
    return False


def check_word_circumlocution(
    target: str,
    target_rank: int,
    level: str,
    replace: str,
    gloss: str,
    spliced_similarity: float,
    gloss_analyzed: AnalyzedSentence,
    lemma_ranks: dict[str, int],
    min_similarity: float = 0.72,
    target_lemma: str = "",
) -> list[str]:
    """Validate one (replace, gloss) candidate; return list of failure reasons."""
    reasons: list[str] = []
    raw_rep = replace.strip()
    raw_gl = gloss.strip()
    rep = _trim_dictionary_chatter(raw_rep, target)
    gl = _trim_dictionary_chatter(raw_gl, target)
    if any(raw_gl.startswith(p) or raw_rep.startswith(p) for p in CHATTER_PREFIXES):
        reasons.append("META_PREFIX")
    if not rep or not gl or rep != raw_rep or gl != raw_gl:
        reasons.append("DICTIONARY_CHATTER")
    if count_words(gl) < 1 or count_words(gl) > 7 or count_words(rep) > 10:
        reasons.append("GLOSS_LENGTH")
    if hebrew_letter_ratio(rep) < 0.7 or hebrew_letter_ratio(gl) < 0.7:
        reasons.append("NOT_HEBREW")
    if _echoes_target_or_lemma(rep, target, target_lemma) or _echoes_target_or_lemma(
        gl, target, target_lemma
    ):
        reasons.append("ROOT_ECHO")
    if spliced_similarity < min_similarity:
        reasons.append("MEANING_DRIFT")

    max_allowed = min(
        WORD_GLOSS_MAX_RANK.get(level, 12_000),
        max(1_500, target_rank),
    )
    hard_gloss_words = [
        lemma
        for tok in gloss_analyzed.tokens
        if (lemma := countable_lemma(tok)) is not None
        and lemma_ranks.get(lemma, UNKNOWN_LEMMA_RANK) > max_allowed
    ]
    if hard_gloss_words:
        reasons.append("GLOSS_TOO_HARD")
    return reasons
