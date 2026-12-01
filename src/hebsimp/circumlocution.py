"""Stage 1 circumlocution engine backed by DictaLM-2.0-Instruct (GGUF).

Handles two tasks without requiring fine-tuning:
1. Single-word / short-phrase circumlocution in sentence context, returning both
   a direct grammatical inline replacement and a short parenthetical gloss.
2. Full-sentence concept unpacking before Stage 2 (1.7B grammar/splitting).
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hebsimp.config import (
    CIRCUMLOCUTION_GGUF_DEFAULT_PATH,
    CIRCUMLOCUTION_MAX_NEW_TOKENS,
    RANDOM_SEED,
)
from hebsimp.local_llm_generator import post_chat_completion, resolve_gpu_layers
from hebsimp.news_pipeline import (
    format_unpack_user_message,
    format_word_user_message,
)
from hebsimp.pair_filter import clean_output

WORD_EXPLAIN_PROMPT = """אתה מורה לעברית למתחילים (רמה א').
הסבר את מילת המטרה בכמה מילים קלות ויומיומיות מאוד (2 עד 5 מילים בלבד!).
אסור לכתוב הקדמות מילון כמו "זה אומר", "זהו ביטוי", "מדובר ב".
תן הסבר מדויק וקל במשמעות (בלי להמציא משמעות רחבה מדי כמו "העולם" במקום "היבשת",
ובלי להשתמש בשורש של מילת המטרה). למילת יחס תן תחליף קצר (כמו "על" / "בקשר ל-").

דוגמה 1:
משפט: אירעו גניבות והתפרצויות באתר.
מטרה: התפרצויות
החלפה: כניסה בכוח למקום
הסבר: כניסה בכוח למקום

דוגמה 2:
משפט: הם המשיכו לדרוש תשלומים תוך ניצול מצוקת החברה.
מטרה: מצוקת
החלפה: המצב הקשה של
הסבר: קושי גדול מאוד

דוגמה 3:
משפט: ראש הממשלה דיבר בעניין ההסכם.
מטרה: בעניין
החלפה: על
הסבר: בקשר ל-

דוגמה 4:
משפט: מנהיגים רבים הגיעו מכל היבשת.
מטרה: היבשת
החלפה: חלק גדול של העולם
הסבר: שטח אדמה גדול כמו אירופה

עכשיו ענה רק על הקלט הבא (בדיוק בפורמט "החלפה:" ו"הסבר:", בלי להעתיק מילים מהמשפט
ובלי להשתמש במילה "{target}"):
משפט: {context}
מטרה: {target}"""

CIRCUMLOCUTION_LEVEL_HINTS: dict[str, str] = {
    "a1": "A1 (מתחילים מאוד - מילים יומיומיות בסיסיות ומשפטים קצרים)",
    "a2": (
        "A2 (לומדי עברית שנה א' - להסביר מונחים פוליטיים, "
        "משפטיים ופורמליים במילים קלות)"
    ),
    "b1": "B1 (רמת ביניים - עברית חדשותית ברורה ופשוטה)",
    "b2": "B2 (רמת ביניים-מתקדמת - פירוק משפטים דחוסים תוך שמירה על מונחים תקניים)",
    "c1": "C1 (מתקדמים - פירוק תחביר מסורבל בלבד תוך שמירה על משלב עיתונאי)",
    "n1": "C1 (מתקדמים - פירוק תחביר מסורבל בלבד תוך שמירה על משלב עיתונאי)",
    "beginner": "מתחילים (רמה בסיסית, להסביר מילים קשות במילים קלות)",
    "intermediate": "B1 (רמת ביניים - עברית חדשותית ברורה ופשוטה)",
    "light": "B2 (רמת ביניים-מתקדמת - פירוק משפטים דחוסים תוך שמירה על מונחים תקניים)",
}

WORD_LEVEL_HINTS: dict[str, str] = {
    "a1": "רמה A1 (מתחילים - מילים יומיומיות בסיסיות בלבד)",
    "a2": "רמה A2 (עברית בסיסית, מותר מילים כמו ממשלה/משטרה/חוק/בית משפט)",
    "b1": "רמה B1 (ביניים - הסבר קצר וברור בעברית פשוטה)",
    "b2": "רמה B2 (ביניים-מתקדמים - מילה נרדפת או הסבר תמציתי בעברית תקנית)",
    "c1": "רמה C1 (מתקדמים - מילה נרדפת מדויקת או ביטוי ברור במשלב תקין)",
    "n1": "רמה C1 (מתקדמים - מילה נרדפת מדויקת או ביטוי ברור במשלב תקין)",
    "beginner": "רמה A2 (עברית בסיסית)",
    "intermediate": "רמה B1 (ביניים - הסבר קצר וברור בעברית פשוטה)",
    "light": "רמה B2 (ביניים-מתקדמים - מילה נרדפת או הסבר תמציתי בעברית תקנית)",
}

SENTENCE_UNPACK_PROMPT = """אתה מורה לעברית פשוטה. פשט את המשפט הבא לרמת "{level}".
הסבר מילים קשות ומונחים משפטיים/פורמליים במילים יומיומיות (מותר להרחיב כדי להסביר
ולפצל למשפטים קצרים).
חובה לשמור על כל השמות, ראשי התיבות (למשל צה"ל -> הצבא (צה"ל)), המספרים
והזמן הדקדוקי של הפעלים.
אם המשפט מתחיל בכינוי גוף (הוא/היא/הם/הן), שמור על הכינוי או החלף בשם המדויק
מההקשר הקודם; אל תמציא מילה כללית כמו "אדם".
החזר שורה אחת של הטקסט המפושט בעברית, בלי הקדמות ובלי להעתיק מילים מהדוגמאות.

דוגמה 1:
משפט: עאהד והנאשמים המשיכו לדרוש תשלומים תוך ניצול מצוקת החברה.
מילים קשות: ניצול, מצוקה
פישוט: עאהד והנאשמים המשיכו לדרוש כסף מהחברה, כי ידעו שהיא נמצאת במצב קשה מאוד.

דוגמה 2:
משפט: תושבים רבים מוחים ברחוב המרכזי נגד העלאת המסים, כך עולה מדיווחים מהשטח.
מילים קשות: מוחה, דיווח
פישוט: הרבה תושבים מפגינים ברחוב הראשי נגד זה שמעלים את המסים, לפי מה שמדווחים מהמקום.

עכשיו פשט רק את המשפט הבא (אסור להעתיק תוכן מדוגמאות 1-2):
{context_block}משפט: {sentence}
מילים קשות: {hard_words}
פישוט:"""

REPLACE_LINE_RE = re.compile(r"^\s*החלפה\s*:\s*(.+)$", re.MULTILINE)
GLOSS_LINE_RE = re.compile(r"^\s*הסבר\s*:\s*(.+)$", re.MULTILINE)


DICTIONARY_META_RE = re.compile(r"\s+(?:פירוש[וה]|משמעות[וה])\s+")
NON_ACRONYM_QUOTE_RE = re.compile(r'(?<![א-תA-Za-z0-9])["״\']|["״\'](?![א-תA-Za-z0-9])')


def _strip_edge_quotes(text: str) -> str:
    return NON_ACRONYM_QUOTE_RE.sub("", text).strip()


def _trim_dictionary_chatter(text: str, target: str = "") -> str:
    """Keep only one crisp gloss, stripping quotes and dictionary meta-talk."""
    cleaned = _strip_edge_quotes(text)
    if DICTIONARY_META_RE.search(cleaned):
        left, right = DICTIONARY_META_RE.split(cleaned, maxsplit=1)
        left_clean = _strip_edge_quotes(left)
        right_clean = _strip_edge_quotes(right)
        if left_clean and (not target or not _echoes_target(left_clean, target)):
            cleaned = left_clean
        elif right_clean:
            cleaned = right_clean
    cleaned = re.split(r"[.!?\n]|,\s*זה\b|\s+-\s+זה\b|\s+או\s+", cleaned, maxsplit=1)[
        0
    ].strip()
    cleaned = re.sub(
        r"^(?:זה אומר(?: ש)?|מדובר ב|הכוונה היא ל?|פירוש[וה] ?)\s*",
        "",
        cleaned,
    ).strip(" ,:-")
    cleaned = _strip_edge_quotes(cleaned)
    return cleaned or _strip_edge_quotes(text).rstrip(".").strip()


def parse_word_circumlocution(raw: str, target: str) -> tuple[str, str]:
    """Extract (inline_replacement, parenthetical_gloss) from model output."""
    text = raw.strip()
    rep_match = REPLACE_LINE_RE.search(text)
    gloss_match = GLOSS_LINE_RE.search(text)

    replacement = clean_output(rep_match.group(1)) if rep_match else ""
    gloss = clean_output(gloss_match.group(1)) if gloss_match else ""

    if not replacement and not gloss:
        first_line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
        cleaned = clean_output(first_line)
        replacement = cleaned or target
        gloss = cleaned or target
    elif not replacement:
        replacement = gloss
    elif not gloss:
        gloss = replacement

    # Strip accidental trailing period and verbose dictionary chatter.
    replacement = _trim_dictionary_chatter(replacement, target) or target
    gloss = _trim_dictionary_chatter(gloss, target) or replacement
    return replacement, gloss


@dataclass
class CircumlocutionResult:
    """Result of explaining a single word/phrase in context."""

    word: str
    replacement: str
    gloss: str
    rendered: str
    style: str


DICTA_NAKDAN_URL = "https://nakdan-u1-0.loadbalancer.dicta.org.il/api"


def parse_nakdan_response(tokens: list[dict[str, Any]], target_word: str) -> str:
    """Extract the top vocalized form of target_word from Dicta Nakdan JSON."""
    clean_target = target_word.strip()
    if not clean_target or not isinstance(tokens, list):
        return clean_target
    for tok in tokens:
        if (
            isinstance(tok, dict)
            and not tok.get("sep")
            and tok.get("word") == clean_target
            and tok.get("options")
        ):
            top = tok["options"][0][0]
            if isinstance(top, str) and top.strip():
                return top.replace("|", "").strip()
    parts: list[str] = []
    for tok in tokens:
        if not isinstance(tok, dict):
            continue
        opts = tok.get("options")
        if tok.get("sep") or not opts:
            parts.append(str(tok.get("word", "")))
        else:
            parts.append(str(opts[0][0]).replace("|", ""))
    joined = "".join(parts).strip()
    return (
        joined
        if joined and " " not in clean_target and " " not in joined
        else clean_target
    )


def fetch_dicta_nikud(word: str, context: str = "", timeout: float = 2.0) -> str:
    """Vocalize word in context via Dicta's Nakdan API, falling back to word."""
    clean_word = word.strip()
    if not clean_word:
        return clean_word
    ctx = context.strip()
    text = ctx if (ctx and clean_word in ctx) else clean_word
    payload = {
        "task": "nakdan",
        "genre": "modern",
        "data": text,
        "addmorph": True,
        "keepqq": False,
        "keepmetagim": False,
    }
    try:
        req = urllib.request.Request(
            DICTA_NAKDAN_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json;charset=UTF-8"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            tokens = json.loads(resp.read().decode("utf-8"))
        return parse_nakdan_response(tokens, clean_word)
    except Exception:
        return clean_word


def _strip_one_prefix(word: str) -> str:
    """Strip at most one leading single-letter Hebrew prefix."""
    if len(word) > 3 and word[0] in "הבולמשכ":
        return word[1:]
    return word


def _echoes_target(text: str, target: str) -> bool:
    """Return True when text repeats target or a close plural/stem inflection."""
    bare_target = _strip_one_prefix(target)
    if target in text or (len(bare_target) >= 3 and bare_target in text):
        return True
    stem = bare_target[:3]
    if len(bare_target) >= 4:
        for raw_tok in text.split():
            tok_bare = _strip_one_prefix(raw_tok.strip(".,:;!?\"'()-"))
            if len(tok_bare) >= 4 and tok_bare.startswith(stem):
                return True
    return False


def _strip_repeated_neighbor(replacement: str, word: str, context: str) -> str:
    """Drop an echoed preceding context word so inline insertion stays clean."""
    match = re.search(rf"(\S+)\s+{re.escape(word)}(?:\s|$|[.,:;!?])", context)
    if match:
        prev_bare = _strip_one_prefix(match.group(1))
        first, *rest = replacement.split(maxsplit=1)
        if rest and _strip_one_prefix(first) == prev_bare:
            return rest[0].strip()
    return replacement


class _BaseCircumlocution:
    """Shared circumlocution prompt/parse/retry logic across local & remote backends."""

    def _ask(self, prompt: str, max_tokens: int, temperature: float = 0.2) -> str:
        raise NotImplementedError

    def _word_prompt(self, word: str, context: str, level: str) -> str:
        prompt = WORD_EXPLAIN_PROMPT.format(context=context, target=word)
        lv = level.strip().lower()
        if lv and lv not in ("a1", "beginner") and lv in WORD_LEVEL_HINTS:
            prompt = prompt.replace("למתחילים (רמה א')", WORD_LEVEL_HINTS[lv], 1)
        return prompt

    def _word_retry(
        self, word: str, context: str, level: str
    ) -> tuple[str, str] | None:
        bare_target = _strip_one_prefix(word)
        hint = WORD_LEVEL_HINTS.get(level.strip().lower(), "2 עד 5 מילים קלות בלבד")
        retry_prompt = (
            f"תן פירוש קצר ופשוט מאוד ({hint}) "
            f'עבור "{word}" בלי להשתמש במילה "{word}" ובלי "זה אומר". '
            "החזר רק את הפירוש:"
        )
        retry_raw = self._ask(retry_prompt, max_tokens=36, temperature=0.0)
        retry_clean = _trim_dictionary_chatter(clean_output(retry_raw), word)
        prefix_pat = (
            rf'^\s*["\']?(?:{re.escape(word)}|{re.escape(bare_target)})'
            r'["\']?\s+(?:היא|הוא|הם|הן|זה|זאת)\s+'
        )
        retry_clean = re.sub(prefix_pat, "", retry_clean).strip()
        if retry_clean and not _echoes_target(retry_clean, word):
            return retry_clean, retry_clean
        return None

    def _unpack_prompt(
        self,
        sentence: str,
        hard_words: list[str] | None,
        level: str,
        prev_context: str,
    ) -> str:
        hard_str = ", ".join(hard_words) if hard_words else "ללא"
        context_block = (
            f"הקשר מהמשפט הקודם (לידיעה בלבד, אל תכתוב אותו מחדש): "
            f"{prev_context.strip()}\n"
            if prev_context.strip()
            else ""
        )
        level_hint = CIRCUMLOCUTION_LEVEL_HINTS.get(level.strip().lower(), level)
        return SENTENCE_UNPACK_PROMPT.format(
            level=level_hint,
            context_block=context_block,
            sentence=sentence.strip(),
            hard_words=hard_str,
        )

    def circumlocute_word(
        self,
        word: str,
        context: str = "",
        style: str = "inline",
        level: str = "a1",
    ) -> CircumlocutionResult:
        """Return an inline replacement or parenthetical gloss for word."""
        clean_word = word.strip()
        ctx = context.strip() or clean_word
        prompt = self._word_prompt(clean_word, ctx, level)
        raw = self._ask(prompt, max_tokens=48, temperature=0.0)
        replacement, gloss = parse_word_circumlocution(raw, clean_word)
        ctx_words = {
            w.strip(".,:;!?\"'")
            for w in ctx.split()
            if w.strip(".,:;!?\"'") != clean_word
        }
        rep_ctx_overlap = sum(
            1 for w in replacement.split() if w.strip(".,:;!?\"'") in ctx_words
        )
        echoes_target = _echoes_target(replacement, clean_word)
        echoes_context = len(ctx_words) >= 3 and rep_ctx_overlap >= 2
        echoes = echoes_target or echoes_context
        gloss_echoes = _echoes_target(gloss, clean_word) or (
            len(ctx_words) >= 3
            and sum(1 for w in gloss.split() if w.strip(".,:;!?\"'") in ctx_words) >= 2
        )
        if (echoes or gloss_echoes) and not gloss_echoes:
            replacement = gloss
        elif (echoes or gloss_echoes) and not echoes:
            gloss = replacement
        elif echoes and gloss_echoes:
            retried = self._word_retry(clean_word, ctx, level)
            if retried is not None:
                replacement, gloss = retried
        replacement = _strip_repeated_neighbor(replacement, clean_word, ctx)
        rendered = f"{clean_word} ({gloss})" if style == "parenthesis" else replacement
        return CircumlocutionResult(
            word=clean_word,
            replacement=replacement,
            gloss=gloss,
            rendered=rendered,
            style=style,
        )

    def circumlocute_sentence(
        self,
        sentence: str,
        hard_words: list[str] | None = None,
        level: str = "intermediate",
        prev_context: str = "",
    ) -> str:
        """Unpack hard concepts in sentence into plainer everyday Hebrew."""
        prompt = self._unpack_prompt(sentence, hard_words, level, prev_context)
        cap = min(CIRCUMLOCUTION_MAX_NEW_TOKENS, max(72, len(sentence.split()) * 6))
        raw = self._ask(prompt, max_tokens=cap, temperature=0.0)
        first_block = raw.split("\n\n", 1)[0]
        first_block = re.split(r"\n\s*(?:משפט|מילים קשות)\s*:", first_block)[0]
        return clean_output(first_block) or sentence


@dataclass(frozen=True)
class CircumlocutionModel(_BaseCircumlocution):
    """Offline GGUF wrapper for DictaLM-2.0-Instruct circumlocution."""

    llm: Any
    n_ctx: int = 1024

    @classmethod
    def load(
        cls,
        gguf_path: Path = CIRCUMLOCUTION_GGUF_DEFAULT_PATH,
        n_ctx: int = 1024,
        n_threads: int | None = None,
        n_gpu_layers: int | None = None,
    ) -> CircumlocutionModel:
        from llama_cpp import Llama

        path = Path(gguf_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Circumlocution GGUF not found at {path}. "
                "Download dicta-il/dictalm2.0-instruct-GGUF (Q4_K_M) first."
            )
        threads = n_threads or max(1, (os.cpu_count() or 4) // 2)
        gpu_layers = resolve_gpu_layers(n_gpu_layers)
        llm = Llama(
            model_path=str(path),
            n_ctx=n_ctx,
            n_threads=threads,
            n_gpu_layers=gpu_layers,
            seed=RANDOM_SEED,
            verbose=False,
        )
        return cls(llm=llm, n_ctx=n_ctx)

    def _ask(self, prompt: str, max_tokens: int, temperature: float = 0.2) -> str:
        # DictaLM-2.0 uses Mistral [INST] user-only turns (no system role).
        response = self.llm.create_chat_completion(
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return response["choices"][0]["message"]["content"] or ""


@dataclass(frozen=True)
class RemoteCircumlocutionModel(_BaseCircumlocution):
    """OpenAI-compatible remote GPU circumlocution client (vLLM / llama-server)."""

    base_url: str
    model: str = "dictalm2.0-instruct"
    api_key: str = ""
    timeout_s: float = 60.0

    def _ask(self, prompt: str, max_tokens: int, temperature: float = 0.2) -> str:
        return post_chat_completion(
            self.base_url,
            self.model,
            [{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
            api_key=self.api_key,
            timeout_s=self.timeout_s,
        )


@dataclass(frozen=True)
class StudentCircumlocutionModel(_BaseCircumlocution):
    """Unified 1.7B student backend supporting word and unpack tasks."""

    generator: Any

    def _ask(self, prompt: str, max_tokens: int, temperature: float = 0.0) -> str:
        return self.generator.complete(
            prompt, temperature=temperature, max_tokens=max_tokens
        )

    def _resolve_level(self, level: str) -> str:
        if hasattr(self.generator, "resolve_prompt_level"):
            return self.generator.resolve_prompt_level(level)
        lv = level.strip().lower()
        return "c1" if lv == "n1" else (lv or "a2")

    def _word_prompt(self, word: str, context: str, level: str) -> str:
        return format_word_user_message(
            word, context=context, level=self._resolve_level(level)
        )

    def _word_retry(
        self, word: str, context: str, level: str
    ) -> tuple[str, str] | None:
        prompt = self._word_prompt(word, context, level)
        raw = self._ask(prompt, max_tokens=48, temperature=0.35)
        rep, gloss = parse_word_circumlocution(raw, word)
        if rep and not _echoes_target(rep, word):
            return rep, (gloss if gloss and not _echoes_target(gloss, word) else rep)
        if gloss and not _echoes_target(gloss, word):
            return gloss, gloss
        return None

    def _unpack_prompt(
        self,
        sentence: str,
        hard_words: list[str] | None,
        level: str,
        prev_context: str,
    ) -> str:
        del hard_words
        return format_unpack_user_message(
            sentence,
            level=self._resolve_level(level),
            prev_context=prev_context,
        )
