"""The systems compared in the evaluation, each as sentences -> outputs.

| system         | what it is                                             |
|----------------|--------------------------------------------------------|
| copy           | returns the source unchanged: the baseline to beat     |
| fallback_only  | the fallback alone (the ladder with no generator)      |
| seq2seq_only   | the trained model's top beam, no validator             |
| seq2seq_hybrid | the ladder with the trained model                      |
| llm_only       | the local LLM's first attempt, no validator            |
| llm_hybrid     | the ladder with the local LLM                          |
| teacher        | Claude's outputs from the dataset (an upper reference) |

Example:
    function = system_function("copy")
    function([<sentence>])  ->  ([<sentence>], [None])
"""

import functools

from hebsimp.config import DATA_DIR
from hebsimp.evaluation import EvalSource, SystemFunction
from hebsimp.generators import Generator, NoGenerator
from hebsimp.jsonl_io import read_jsonl
from hebsimp.simplifier import build_generator, simplify_many

TEACHER_SPLITS = ("train", "dev", "test")


def copy_system(sentences: list[str]) -> tuple[list[str], list[str | None]]:
    return list(sentences), [None] * len(sentences)


def ladder_system(generator: Generator) -> SystemFunction:
    """Return a system that runs the decision ladder with the generator."""

    def run(sentences: list[str]) -> tuple[list[str], list[str | None]]:
        results = simplify_many(sentences, generator)
        return [r.text for r in results], [r.path.value for r in results]

    return run


def first_candidate_system(generator: Generator) -> SystemFunction:
    """Return a system that takes the generator's first candidate, unchecked."""

    def run(sentences: list[str]) -> tuple[list[str], list[str | None]]:
        outputs = []
        for sentence in sentences:
            candidates = generator.generate_candidates(sentence)
            outputs.append(candidates[0] if candidates else sentence)
        return outputs, [None] * len(sentences)

    return run


@functools.cache
def shared_generator(name: str, llm_4bit: bool) -> Generator:
    """Load each generator once, even when two systems use it."""
    return build_generator(name, llm_4bit=llm_4bit)


def system_function(name: str, llm_4bit: bool = False) -> SystemFunction:
    """Return the function that runs the named system (not teacher)."""
    if name == "copy":
        return copy_system
    if name == "fallback_only":
        return ladder_system(NoGenerator())
    model = "seq2seq" if name.startswith("seq2seq") else "local_llm"
    generator = shared_generator(model, llm_4bit)
    if name.endswith("_only"):
        return first_candidate_system(generator)
    return ladder_system(generator)


@functools.cache
def teacher_pairs() -> tuple[dict, ...]:
    """Return every valid pair of the dataset (Claude's outputs)."""
    pairs = []
    for split in TEACHER_SPLITS:
        path = DATA_DIR / f"pairs_{split}.jsonl"
        if path.exists():
            pairs.extend(read_jsonl(path))
    return tuple(pairs)


def teacher_sources(sources: list[EvalSource]) -> list[EvalSource]:
    """Return the sources that have a teacher output."""
    known = {pair["id"] for pair in teacher_pairs()}
    return [source for source in sources if source.id in known]


def teacher_system(sentences: list[str]) -> tuple[list[str], list[str | None]]:
    by_text = {pair["source"]: pair["output"] for pair in teacher_pairs()}
    return [by_text[sentence] for sentence in sentences], [None] * len(sentences)
