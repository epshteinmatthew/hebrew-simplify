"""Fake stand-ins for local LLM generators during rehearsal and offline tests."""

import functools
import threading
from dataclasses import dataclass

MODEL_LOCK = threading.Lock()


@functools.cache
def fallback_output(sentence: str) -> str:
    from hebsimp.analyzer import analyze
    from hebsimp.substitutor import real_fallback_tools, substitute_hard_words

    analyzed = analyze([sentence], show_progress=False)[0]
    return substitute_hard_words(analyzed, real_fallback_tools()).text


def fake_teacher_output(sentence: str) -> str:
    """Return the real fallback's output for the sentence (the fake teacher)."""
    with MODEL_LOCK:
        return fallback_output(sentence)


@dataclass(frozen=True)
class FakeLocalLLM:
    """Stands in for the local LLM generator: returns the fallback's output."""

    name: str = "local_llm"

    def generate_candidates(self, sentence: str) -> list[str]:
        output = fake_teacher_output(sentence)
        return [output] if output != sentence else []
