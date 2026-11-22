"""The decision ladder: how the simplifier chooses its output for one sentence.

Each sentence goes down five rungs and stops at the first that applies:

    1. ALREADY_SIMPLE  no hard words and not too long: return it unchanged
    2. MODEL           the first generator candidate the validator accepts
    3. FALLBACK        the fallback's output, if the validator accepts it
    4. PARTIAL         the fallback replaced some words but not enough to pass
    5. UNCHANGED       nothing worked: return the original

Example:
    simplify(<sentence with one rare word>, NoGenerator())
    ->  SimplifyResult(text=<sentence with a common word>, path=FALLBACK, ...)

The model work (analysis, generation, validation) is batched in
simplify_many; choose_output holds the policy and reads only the evidence
gathered for one sentence.
"""

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from enum import StrEnum

from hebsimp.analyzer import analyze
from hebsimp.generators import Generator, generate_for_all
from hebsimp.records import AnalyzedSentence, ValidationResult
from hebsimp.substitutor import (
    Change,
    SubstitutionResult,
    real_fallback_tools,
    substitute_hard_words,
)
from hebsimp.validator import needs_simplifying, offlist_lemmas, validate_many
from hebsimp.whitelist import load_whitelist

AnalyzeFunction = Callable[[list[str]], list[AnalyzedSentence]]
ValidateFunction = Callable[[list[tuple[str, str]]], list[ValidationResult]]
FallbackFunction = Callable[[AnalyzedSentence], SubstitutionResult]


class SimplifyPath(StrEnum):
    """Which rung of the ladder produced the output."""

    ALREADY_SIMPLE = "ALREADY_SIMPLE"
    MODEL = "MODEL"
    FALLBACK = "FALLBACK"
    PARTIAL = "PARTIAL"
    UNCHANGED = "UNCHANGED"


@dataclass(frozen=True)
class RejectedCandidate:
    """A candidate output the validator turned down, and why."""

    text: str
    # "model" or "fallback".
    origin: str
    reasons: list[str]


@dataclass(frozen=True)
class SimplifyResult:
    """The simplifier's output for one sentence."""

    text: str
    path: SimplifyPath
    # Off-list lemmas still in the output (empty when the output passed).
    remaining_hard_words: list[str]
    failures: list[RejectedCandidate] = field(default_factory=list)
    # Words the fallback replaced (FALLBACK and PARTIAL only).
    changes: list[Change] = field(default_factory=list)


@dataclass(frozen=True)
class LadderTools:
    """The models the ladder uses, swappable for fakes in tests."""

    analyze_function: AnalyzeFunction
    validate_function: ValidateFunction
    fallback_function: FallbackFunction
    whitelist: frozenset[str]


@dataclass(frozen=True)
class Evidence:
    """Everything gathered about one sentence before the ladder decides."""

    sentence: AnalyzedSentence
    needs_simplifying: bool
    # Each generator candidate with the validator's verdict, best first.
    model_verdicts: list[tuple[str, ValidationResult]] = field(default_factory=list)
    fallback: SubstitutionResult | None = None
    # None when the fallback changed nothing, so there was nothing to validate.
    fallback_verdict: ValidationResult | None = None


def reasons_of(verdict: ValidationResult) -> list[str]:
    return [failure.reason.value for failure in verdict.failures]


def rejected_candidates(evidence: Evidence) -> list[RejectedCandidate]:
    """Return every candidate the validator turned down for this sentence."""
    rejected = []
    for text, verdict in evidence.model_verdicts:
        if not verdict.passed:
            rejected.append(RejectedCandidate(text, "model", reasons_of(verdict)))
    verdict = evidence.fallback_verdict
    if verdict is not None and not verdict.passed:
        reasons = reasons_of(verdict)
        rejected.append(RejectedCandidate(evidence.fallback.text, "fallback", reasons))
    return rejected


# --- The policy -------------------------------------------------------------------


def choose_output(evidence: Evidence, whitelist: frozenset[str]) -> SimplifyResult:
    """Walk the five rungs for one sentence and return the first that applies."""
    original = evidence.sentence.text
    failures = rejected_candidates(evidence)

    # Rung 1, ALREADY_SIMPLE: no hard words and short enough; leave it alone.
    if not evidence.needs_simplifying:
        return SimplifyResult(original, SimplifyPath.ALREADY_SIMPLE, [])

    # Rung 2, MODEL: the first generator candidate that passes the validator.
    for text, verdict in evidence.model_verdicts:
        if verdict.passed:
            return SimplifyResult(text, SimplifyPath.MODEL, [], failures)

    # Rung 3, FALLBACK: the fallback's output, if it passes the validator.
    fallback = evidence.fallback
    if evidence.fallback_verdict is not None and evidence.fallback_verdict.passed:
        return SimplifyResult(
            fallback.text, SimplifyPath.FALLBACK, [], failures, fallback.changes
        )

    # Rung 4, PARTIAL: the fallback replaced at least one word. Each change
    # already passed the fallback's own safety rules, so keep them.
    if fallback is not None and fallback.changes:
        remaining = fallback.remaining_hard_words
        return SimplifyResult(
            fallback.text, SimplifyPath.PARTIAL, remaining, failures, fallback.changes
        )

    # Rung 5, UNCHANGED: nothing worked; return the original.
    remaining = offlist_lemmas(evidence.sentence, whitelist)
    return SimplifyResult(original, SimplifyPath.UNCHANGED, remaining, failures)


# --- Gathering the evidence, batched -----------------------------------------------


def gather_model_verdicts(
    texts: list[str], generator: Generator, tools: LadderTools
) -> list[list[tuple[str, ValidationResult]]]:
    """Return each sentence's generator candidates with their verdicts."""
    candidates = generate_for_all(generator, texts)
    pairs = []
    for text, sentence_candidates in zip(texts, candidates, strict=True):
        for candidate in sentence_candidates:
            pairs.append((text, candidate))
    verdicts = iter(tools.validate_function(pairs) if pairs else [])
    grouped = []
    for sentence_candidates in candidates:
        group = []
        for candidate in sentence_candidates:
            group.append((candidate, next(verdicts)))
        grouped.append(group)
    return grouped


def model_passed(item: Evidence) -> bool:
    return any(verdict.passed for _text, verdict in item.model_verdicts)


def add_fallback(evidence: list[Evidence], tools: LadderTools) -> list[Evidence]:
    """Run the fallback where no model candidate passed, and validate its outputs."""
    updated = []
    for item in evidence:
        if item.needs_simplifying and not model_passed(item):
            item = replace(item, fallback=tools.fallback_function(item.sentence))
        updated.append(item)
    changed = []
    for index, item in enumerate(updated):
        if item.fallback is not None and item.fallback.changes:
            changed.append(index)
    pairs = [(updated[i].sentence.text, updated[i].fallback.text) for i in changed]
    verdicts = tools.validate_function(pairs) if pairs else []
    for index, verdict in zip(changed, verdicts, strict=True):
        updated[index] = replace(updated[index], fallback_verdict=verdict)
    return updated


def simplify_many(
    sentences: list[str], generator: Generator, tools: LadderTools | None = None
) -> list[SimplifyResult]:
    """Simplify each sentence, batching analysis, generation and validation."""
    if tools is None:
        tools = real_ladder_tools()
    analyzed = tools.analyze_function(sentences)
    needing = []
    for sentence in analyzed:
        needing.append(needs_simplifying(sentence, tools.whitelist))
    texts_needing = [s.text for s, need in zip(analyzed, needing, strict=True) if need]
    model_verdicts = iter(gather_model_verdicts(texts_needing, generator, tools))
    evidence = []
    for sentence, need in zip(analyzed, needing, strict=True):
        verdicts = next(model_verdicts) if need else []
        evidence.append(Evidence(sentence, need, verdicts))
    evidence = add_fallback(evidence, tools)
    return [choose_output(item, tools.whitelist) for item in evidence]


def simplify(
    sentence: str, generator: Generator, tools: LadderTools | None = None
) -> SimplifyResult:
    """Simplify one sentence. Use simplify_many for more than a few."""
    return simplify_many([sentence], generator, tools)[0]


def real_ladder_tools() -> LadderTools:
    """Return the ladder tools backed by the real models and data files."""
    fallback_tools = real_fallback_tools()
    return LadderTools(
        analyze_function=lambda texts: analyze(texts, show_progress=False),
        validate_function=validate_many,
        fallback_function=lambda s: substitute_hard_words(s, fallback_tools),
        whitelist=load_whitelist(),
    )


# --- Choosing a generator ------------------------------------------------------------

GENERATOR_NAMES = ("seq2seq", "local_llm", "none")


def sentence_hard_words(sentence: str) -> list[str]:
    """Return the sentence's off-list lemmas (for the local LLM's second attempt)."""
    analyzed = analyze([sentence], show_progress=False)[0]
    return offlist_lemmas(analyzed, load_whitelist())


def build_generator(name: str, model_dir=None, llm_4bit: bool = False) -> Generator:
    """Return the named generator. In rehearsal, local_llm is the fake one."""
    from hebsimp.config import REHEARSAL
    from hebsimp.generators import NoGenerator

    if name == "none":
        return NoGenerator()
    if name == "seq2seq":
        from hebsimp.seq2seq_generator import DEFAULT_MODEL_DIR, Seq2SeqGenerator

        return Seq2SeqGenerator.load(model_dir or DEFAULT_MODEL_DIR)
    if name == "local_llm":
        if REHEARSAL:
            from hebsimp.fakes import FakeLocalLLM

            return FakeLocalLLM()
        from hebsimp.local_llm_generator import LocalLLMGenerator

        return LocalLLMGenerator.load(sentence_hard_words, load_in_4bit=llm_4bit)
    raise ValueError(f"Unknown generator {name!r}; use one of {GENERATOR_NAMES}.")
