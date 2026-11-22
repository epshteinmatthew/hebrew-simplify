"""Build the system prompt and the per-sentence user message for generation.

The system prompt is the rules in prompts/system.md followed by the example
pairs in prompts/fewshot.jsonl. It is the same for every request, so it is
the part that prompt caching stores.

Example:
    build_user_message(source, "plain")
    ->  "<sentence>...</sentence>"
    build_user_message(source, "with_hints")
    ->  "<sentence>...</sentence>\\n<hard_words>..., ...</hard_words>"
"""

import hashlib

from hebsimp.config import FEWSHOT_PATH, PROMPT_VARIANTS, PROMPTS_DIR
from hebsimp.jsonl_io import read_jsonl
from hebsimp.records import SourceSentence

SYSTEM_RULES_PATH = PROMPTS_DIR / "system.md"


def load_fewshot() -> list[dict]:
    """Return the example pairs, each with "source" and "simple"."""
    if not FEWSHOT_PATH.exists():
        raise FileNotFoundError(
            f"{FEWSHOT_PATH} not found. Choose about 10 pairs from "
            "prompts/fewshot_candidates.md and save them there, one "
            '{"source": ..., "simple": ...} per line.'
        )
    return read_jsonl(FEWSHOT_PATH)


def format_example(pair: dict) -> str:
    """Return one example pair in the same tags the user message uses."""
    return (
        "<example>\n"
        f"<sentence>{pair['source']}</sentence>\n"
        f"<simple>{pair['simple']}</simple>\n"
        "</example>"
    )


def build_system_prompt() -> str:
    """Return the rules, then the examples."""
    rules = SYSTEM_RULES_PATH.read_text(encoding="utf-8").strip()
    examples = []
    for pair in load_fewshot():
        examples.append(format_example(pair))
    return rules + "\n\nExamples:\n\n" + "\n\n".join(examples) + "\n"


def build_user_message(source: SourceSentence, variant: str) -> str:
    """Return the user message for one source in the given variant."""
    if variant not in PROMPT_VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; use one of {PROMPT_VARIANTS}.")
    hard_words = source.offlist_lemmas if variant == "with_hints" else None
    return build_message_for_text(source.text, hard_words)


def build_message_for_text(text: str, hard_words: list[str] | None = None) -> str:
    """Return the user message for a sentence, listing hard words if given."""
    message = f"<sentence>{text}</sentence>"
    if hard_words:
        message += f"\n<hard_words>{', '.join(hard_words)}</hard_words>"
    return message


def prompt_sha256(system_prompt: str) -> str:
    """Return the SHA-256 hex digest of the rendered system prompt."""
    return hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()
