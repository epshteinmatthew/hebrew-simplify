"""Plain-text helpers for Hebrew: sentence splitting, counting and cleaning.

None of these need the analyzer model, so they are fast enough to run on all
of Wikipedia before the slow analysis step.

Example:
    split_sentences("A b c. D e f.")  ->  ["A b c.", "D e f."]
    count_words("A b c.")             ->  3

Niqqud (vowel marks) is defined in docs/GLOSSARY.md.
"""

import functools
import re
import unicodedata

from hebsimp.config import (
    ABBREVIATIONS_PATH,
    MIN_HEBREW_LETTER_RATIO,
    SOURCE_MAX_WORDS,
    SOURCE_MIN_WORDS,
)

# Terminal punctuation, optionally followed by closing quotes or brackets,
# then whitespace. The lookbehind keeps the punctuation with its sentence.
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])([\"'”’)]*)\s+")

TERMINAL_PUNCTUATION = (".", "!", "?")

# Characters that mean the text is leftover wiki markup, not prose.
MARKUP_CHARACTERS = frozenset("=|{}[]<>")

# The 27 Hebrew letters, including final forms (alef to tav).
HEBREW_LETTER_FIRST = "א"
HEBREW_LETTER_LAST = "ת"

# One-letter prefixes written joined to the next word (and, the, in, to,
# from, that, as). A name may lose or gain one when a sentence is reworded.
ONE_LETTER_PREFIXES = frozenset("ובהלמשכ")


@functools.cache
def load_abbreviations() -> frozenset[str]:
    """Return the abbreviations after which a period does not end a sentence."""
    if not ABBREVIATIONS_PATH.exists():
        raise FileNotFoundError(
            f"{ABBREVIATIONS_PATH} not found. It ships with the repository; "
            "restore it with `git checkout -- tests/fixtures`."
        )
    lines = ABBREVIATIONS_PATH.read_text(encoding="utf-8").splitlines()
    return frozenset(line.strip() for line in lines if line.strip())


def ends_with_non_final_period(piece: str) -> bool:
    """Return True when piece ends in a period that is not a sentence end."""
    if not piece.endswith("."):
        return False
    last_word = piece.split()[-1]
    if last_word in load_abbreviations():
        return True
    # A single letter and a period is an initial, as in a person's name.
    return len(last_word) == 2 and last_word[0].isalpha()


def split_sentences(paragraph: str) -> list[str]:
    """Split a paragraph into sentences on . ! ? followed by whitespace."""
    pieces = []
    position = 0
    for match in SENTENCE_BOUNDARY.finditer(paragraph):
        # Keep closing quotes (group 1) with the sentence they close.
        pieces.append(paragraph[position : match.start() + len(match.group(1))])
        position = match.end()
    pieces.append(paragraph[position:])

    sentences = []
    for piece in pieces:
        piece = piece.strip()
        if not piece:
            continue
        if sentences and ends_with_non_final_period(sentences[-1]):
            sentences[-1] = sentences[-1] + " " + piece
        else:
            sentences.append(piece)
    return sentences


def count_words(sentence: str) -> int:
    """Return the number of whitespace-separated words."""
    return len(sentence.split())


def is_hebrew_letter(character: str) -> bool:
    """Return True for the Hebrew letters alef to tav."""
    return HEBREW_LETTER_FIRST <= character <= HEBREW_LETTER_LAST


def hebrew_letter_ratio(text: str) -> float:
    """Return Hebrew letters divided by all letters (0.0 when there are none)."""
    letter_count = 0
    hebrew_count = 0
    for character in text:
        if character.isalpha():
            letter_count += 1
            if is_hebrew_letter(character):
                hebrew_count += 1
    if letter_count == 0:
        return 0.0
    return hebrew_count / letter_count


def fold_for_matching(text: str) -> str:
    """Return text without niqqud and in lower case, for comparing spellings.

    The analyzer lower-cases Latin words and drops niqqud, so a name must be
    compared in this form. Example: "Eugene" -> "eugene".
    """
    kept = []
    for character in unicodedata.normalize("NFC", text):
        if unicodedata.category(character) != "Mn":
            kept.append(character)
    return "".join(kept).casefold()


def normalize_for_dedup(text: str) -> str:
    """Return text without niqqud and punctuation, with single spaces."""
    kept = []
    for character in unicodedata.normalize("NFC", text):
        category = unicodedata.category(character)
        if category == "Mn":
            # Combining marks: niqqud and cantillation.
            continue
        if category.startswith("P"):
            # Punctuation becomes a space, so a hyphen still separates words.
            kept.append(" ")
            continue
        kept.append(character)
    return " ".join("".join(kept).split())


def has_markup(text: str) -> bool:
    """Return True when text contains a wiki markup character."""
    return any(character in MARKUP_CHARACTERS for character in text)


def is_clean_sentence(sentence: str) -> bool:
    """Return True when the sentence is usable prose of the allowed length."""
    word_count = count_words(sentence)
    if word_count < SOURCE_MIN_WORDS or word_count > SOURCE_MAX_WORDS:
        return False
    if hebrew_letter_ratio(sentence) < MIN_HEBREW_LETTER_RATIO:
        return False
    if not sentence.endswith(TERMINAL_PUNCTUATION):
        return False
    return not has_markup(sentence)
