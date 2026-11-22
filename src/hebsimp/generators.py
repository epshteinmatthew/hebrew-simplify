"""The Generator interface: anything that proposes simplifications of a sentence.

The decision ladder (simplifier.py) knows only this interface, so the
trained model, the local LLM and a fake for tests are interchangeable.

Example:
    generator = FakeGenerator({<sentence>: [<rewrite 1>, <rewrite 2>]})
    generator.generate_candidates(<sentence>)  ->  [<rewrite 1>, <rewrite 2>]
"""

from dataclasses import dataclass, field
from typing import Protocol


class Generator(Protocol):
    """Proposes simplifications; the validator decides which, if any, to use."""

    name: str

    def generate_candidates(self, sentence: str) -> list[str]:
        """Proposed simplifications, best first. May be empty."""
        ...


def generate_for_all(generator: Generator, sentences: list[str]) -> list[list[str]]:
    """Return the candidates for each sentence, batched when the generator can."""
    generate_many = getattr(generator, "generate_many", None)
    if generate_many is not None:
        return generate_many(sentences)
    return [generator.generate_candidates(sentence) for sentence in sentences]


@dataclass(frozen=True)
class NoGenerator:
    """Proposes nothing, so the ladder goes straight to the fallback."""

    name: str = "none"

    def generate_candidates(self, sentence: str) -> list[str]:
        return []


@dataclass(frozen=True)
class FakeGenerator:
    """Returns canned candidates, for tests and rehearsal."""

    outputs: dict[str, list[str]] = field(default_factory=dict)
    name: str = "fake"

    def generate_candidates(self, sentence: str) -> list[str]:
        return list(self.outputs.get(sentence, []))
