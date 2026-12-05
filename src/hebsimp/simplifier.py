"""The decision ladder: how the simplifier chooses its output for one sentence.

Each sentence goes down five rungs and stops at the first that applies:

    1. ALREADY_SIMPLE  no hard words and not too long: return it unchanged
    2. MODEL           the simplest generator candidate the validator accepts
    3. FALLBACK        the fallback's output, if the validator accepts it
    4. PARTIAL         the fallback replaced some words but not enough to pass
    5. UNCHANGED       nothing worked: return the original

When multiple validation profiles (--rungs) are provided, Rung 2 checks the
generated candidates across profiles from strictest to lightest without
re-running the generator, analyzer, or LaBSE.

Example:
    simplify(<sentence with one rare word>, NoGenerator())
    ->  SimplifyResult(text=<sentence with a common word>, path=FALLBACK, ...)
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum

from hebsimp.analyzer import analyze
from hebsimp.config import FACTUALITY_NLI_DIR
from hebsimp.generators import Generator, generate_for_all
from hebsimp.hebrew_text import count_words, split_sentences
from hebsimp.nli import NLIFunction, NLIScore, get_nli_verifier
from hebsimp.records import AnalyzedSentence, ValidationResult
from hebsimp.substitutor import (
    Change,
    SubstitutionResult,
    real_fallback_tools,
    substitute_hard_words,
)
from hebsimp.syntax import measure_syntax
from hebsimp.validator import (
    ValidationProfile,
    check_pair,
    default_profile,
    labse_similarities,
    needs_simplifying,
    offlist_lemmas,
    validate_many,
)
from hebsimp.whitelist import countable_lemma, load_lemma_ranks, load_whitelist

AnalyzeFunction = Callable[[list[str]], list[AnalyzedSentence]]
ValidateFunction = Callable[[list[tuple[str, str]]], list[ValidationResult]]
FallbackFunction = Callable[[AnalyzedSentence], SubstitutionResult]
SimilarityFunction = Callable[[list[str], list[str]], list[float]]

UNKNOWN_LEMMA_RANK = 100_000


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
    # Name of the validation profile that accepted or evaluated this result.
    rung: str | None = None


@dataclass(frozen=True)
class LadderTools:
    """The models the ladder uses, swappable for fakes in tests."""

    analyze_function: AnalyzeFunction
    validate_function: ValidateFunction
    fallback_function: FallbackFunction
    whitelist: frozenset[str]
    similarity_function: SimilarityFunction | None = None
    lemma_ranks: dict[str, int] | None = None
    nli_function: NLIFunction | None = None
    run_nli: str = "always"


@dataclass(frozen=True)
class Evidence:
    """Everything gathered about one sentence before the ladder decides."""

    sentence: AnalyzedSentence
    needs_simplifying: bool
    # Each generator candidate with the validator's verdict (legacy / fake path).
    model_verdicts: list[tuple[str, ValidationResult]] = field(default_factory=list)
    # Pre-analyzed candidates + similarities for multi-rung checking.
    model_analyzed: list[tuple[AnalyzedSentence, float]] = field(default_factory=list)
    fallback: SubstitutionResult | None = None
    fallback_analyzed: tuple[AnalyzedSentence, float] | None = None
    # None when the fallback changed nothing, so there was nothing to validate.
    fallback_verdict: ValidationResult | None = None
    prev_context: str = ""


def reasons_of(verdict: ValidationResult) -> list[str]:
    return [failure.reason.value for failure in verdict.failures]


def simplicity_rank_key(
    output: AnalyzedSentence,
    similarity: float,
    whitelist: frozenset[str],
    lemma_ranks: dict[str, int] | None,
) -> tuple[int, int, int, float, int, float]:
    """Rank passing candidates: fewest hard words, flattest syntax & register."""
    offlist_count = len(offlist_lemmas(output, whitelist))
    metrics = measure_syntax(output)
    subclauses = metrics.max_subclauses_per_sent
    register_penalty = (
        metrics.literary_register_count
        + metrics.passive_total
        + metrics.bound_clitic_count
    )
    ranks = []
    if lemma_ranks:
        for token in output.tokens:
            lemma = countable_lemma(token)
            if lemma is not None:
                ranks.append(lemma_ranks.get(lemma, UNKNOWN_LEMMA_RANK))
    mean_rank = sum(ranks) / len(ranks) if ranks else 0.0
    sentences = split_sentences(output.text)
    max_words = max(
        (count_words(s) for s in sentences), default=count_words(output.text)
    )
    return (
        offlist_count,
        subclauses,
        register_penalty,
        mean_rank,
        max_words,
        -similarity,
    )


def evaluate_candidates_for_profile(
    evidence: Evidence,
    profile: ValidationProfile,
    nli_function: NLIFunction | None = None,
    run_nli: str = "always",
) -> list[tuple[str, AnalyzedSentence | None, ValidationResult]]:
    """Return (text, analyzed_or_none, verdict) for every model candidate."""
    if evidence.model_analyzed:
        evaluated = []
        for cand_sentence, similarity in evidence.model_analyzed:
            verdict = check_pair(
                evidence.sentence,
                cand_sentence,
                similarity,
                profile=profile,
                prev_context=evidence.prev_context,
                nli_function=nli_function,
                run_nli=run_nli,
            )
            evaluated.append((cand_sentence.text, cand_sentence, verdict))
        return evaluated
    return [(text, None, verdict) for text, verdict in evidence.model_verdicts]


def evaluate_fallback_for_profile(
    evidence: Evidence,
    profile: ValidationProfile,
    nli_function: NLIFunction | None = None,
    run_nli: str = "always",
) -> ValidationResult | None:
    if evidence.fallback_analyzed is not None:
        fb_sentence, similarity = evidence.fallback_analyzed
        return check_pair(
            evidence.sentence,
            fb_sentence,
            similarity,
            profile=profile,
            prev_context=evidence.prev_context,
            nli_function=nli_function,
            run_nli=run_nli,
        )
    return evidence.fallback_verdict


def collect_failures(
    model_results: list[tuple[str, AnalyzedSentence | None, ValidationResult]],
    fallback_text: str | None,
    fallback_verdict: ValidationResult | None,
) -> list[RejectedCandidate]:
    rejected = []
    for text, _analyzed, verdict in model_results:
        if not verdict.passed:
            rejected.append(RejectedCandidate(text, "model", reasons_of(verdict)))
    if fallback_verdict is not None and not fallback_verdict.passed and fallback_text:
        rejected.append(
            RejectedCandidate(fallback_text, "fallback", reasons_of(fallback_verdict))
        )
    return rejected


# --- The policy -------------------------------------------------------------------


def choose_output(
    evidence: Evidence,
    whitelist: frozenset[str],
    profiles: tuple[ValidationProfile, ...] | None = None,
    lemma_ranks: dict[str, int] | None = None,
    record_rung: bool = False,
    allow_partial: bool = True,
    nli_function: NLIFunction | None = None,
    run_nli: str = "always",
) -> SimplifyResult:
    """Walk the five rungs for one sentence and return the first that applies."""
    original = evidence.sentence.text
    active_profiles = profiles or (default_profile(whitelist),)
    lightest = active_profiles[-1]
    rung_tag = lightest.name if record_rung else None

    # Rung 1, ALREADY_SIMPLE: no hard words and short enough; leave it alone.
    if not evidence.needs_simplifying:
        return SimplifyResult(
            original,
            SimplifyPath.ALREADY_SIMPLE,
            [],
            rung=active_profiles[0].name if record_rung else None,
        )

    fallback = evidence.fallback
    fallback_text = fallback.text if fallback is not None else None
    fallback_verdict = evaluate_fallback_for_profile(
        evidence, lightest, nli_function=nli_function, run_nli=run_nli
    )

    # Rung 2, MODEL: try profiles strictest -> lightest, pick simplest passing beam.
    last_model_results: list[tuple[str, AnalyzedSentence | None, ValidationResult]] = []
    for profile in active_profiles:
        evaluated = evaluate_candidates_for_profile(
            evidence, profile, nli_function=nli_function, run_nli=run_nli
        )
        last_model_results = evaluated
        passing = [item for item in evaluated if item[2].passed]
        if passing:
            if all(item[1] is not None for item in passing):
                chosen_text, _cand, _verdict = min(
                    passing,
                    key=lambda item: simplicity_rank_key(
                        item[1],  # type: ignore[arg-type]
                        item[2].similarity,
                        profile.whitelist,
                        lemma_ranks,
                    ),
                )
            else:
                chosen_text = passing[0][0]
            failures = collect_failures(evaluated, fallback_text, fallback_verdict)
            return SimplifyResult(
                chosen_text,
                SimplifyPath.MODEL,
                [],
                failures,
                rung=profile.name if record_rung else None,
            )

    failures = collect_failures(last_model_results, fallback_text, fallback_verdict)

    # Rung 3, FALLBACK: the fallback's output, if the lightest validator accepts it.
    if (
        fallback_verdict is not None
        and fallback_verdict.passed
        and fallback is not None
    ):
        return SimplifyResult(
            fallback.text,
            SimplifyPath.FALLBACK,
            [],
            failures,
            fallback.changes,
            rung=rung_tag,
        )

    # Rung 4, PARTIAL: the fallback replaced at least one word safely.
    if allow_partial and fallback is not None and fallback.changes:
        return SimplifyResult(
            fallback.text,
            SimplifyPath.PARTIAL,
            fallback.remaining_hard_words,
            failures,
            fallback.changes,
            rung=rung_tag,
        )

    # Rung 5, UNCHANGED: nothing worked; return the original.
    remaining = offlist_lemmas(evidence.sentence, lightest.whitelist)
    return SimplifyResult(
        original,
        SimplifyPath.UNCHANGED,
        remaining,
        failures,
        rung=rung_tag,
    )


# --- Gathering the evidence, batched -----------------------------------------------


def gather_model_evidence(
    analyzed_sources: list[AnalyzedSentence],
    needing: list[bool],
    generator: Generator,
    tools: LadderTools,
    use_profile_path: bool,
) -> tuple[
    list[list[tuple[AnalyzedSentence, float]]],
    list[list[tuple[str, ValidationResult]]],
]:
    """Generate candidates for sentences needing work and analyze/score them once."""
    texts_needing = [
        s.text for s, need in zip(analyzed_sources, needing, strict=True) if need
    ]
    candidates_by_needing = generate_for_all(generator, texts_needing)
    pairs: list[tuple[str, str]] = []
    for text, sentence_candidates in zip(
        texts_needing, candidates_by_needing, strict=True
    ):
        for candidate in sentence_candidates:
            pairs.append((text, candidate))

    if use_profile_path and tools.similarity_function is not None:
        cand_texts = [cand for _src, cand in pairs]
        analyzed_cands = tools.analyze_function(cand_texts) if cand_texts else []
        sims = (
            tools.similarity_function([s for s, _c in pairs], cand_texts)
            if pairs
            else []
        )
        cand_iter = iter(zip(analyzed_cands, sims, strict=True))
        per_sentence_analyzed: list[list[tuple[AnalyzedSentence, float]]] = []
        for sentence_candidates in candidates_by_needing:
            per_sentence_analyzed.append([next(cand_iter) for _ in sentence_candidates])
        return per_sentence_analyzed, [[] for _ in candidates_by_needing]

    verdicts = iter(tools.validate_function(pairs) if pairs else [])
    per_sentence_verdicts: list[list[tuple[str, ValidationResult]]] = []
    for sentence_candidates in candidates_by_needing:
        per_sentence_verdicts.append(
            [(cand, next(verdicts)) for cand in sentence_candidates]
        )
    return [[] for _ in candidates_by_needing], per_sentence_verdicts


def model_passed_any(
    item: Evidence,
    profiles: tuple[ValidationProfile, ...],
    nli_function: NLIFunction | None = None,
    run_nli: str = "always",
) -> bool:
    for profile in profiles:
        if any(
            verdict.passed
            for _text, _cand, verdict in evaluate_candidates_for_profile(
                item, profile, nli_function=nli_function, run_nli=run_nli
            )
        ):
            return True
    return False


def add_fallback(
    evidence: list[Evidence],
    tools: LadderTools,
    profiles: tuple[ValidationProfile, ...],
    use_profile_path: bool,
    nli_function: NLIFunction | None = None,
) -> list[Evidence]:
    """Run the fallback where no model candidate passed, and validate its outputs."""
    updated = []
    for item in evidence:
        if item.needs_simplifying and not model_passed_any(
            item, profiles, nli_function=nli_function, run_nli=tools.run_nli
        ):
            item = replace(item, fallback=tools.fallback_function(item.sentence))
        updated.append(item)
    changed = [
        index
        for index, item in enumerate(updated)
        if item.fallback is not None and item.fallback.changes
    ]
    if not changed:
        return updated

    if use_profile_path and tools.similarity_function is not None:
        fb_texts = [updated[i].fallback.text for i in changed]  # type: ignore[union-attr]
        src_texts = [updated[i].sentence.text for i in changed]
        analyzed_fbs = tools.analyze_function(fb_texts)
        sims = tools.similarity_function(src_texts, fb_texts)
        for index, fb_sentence, sim in zip(changed, analyzed_fbs, sims, strict=True):
            updated[index] = replace(
                updated[index], fallback_analyzed=(fb_sentence, sim)
            )
        return updated

    pairs = [(updated[i].sentence.text, updated[i].fallback.text) for i in changed]  # type: ignore[union-attr]
    verdicts = tools.validate_function(pairs)
    for index, verdict in zip(changed, verdicts, strict=True):
        updated[index] = replace(updated[index], fallback_verdict=verdict)
    return updated


def simplify_many(
    sentences: list[str],
    generator: Generator,
    tools: LadderTools | None = None,
    profile: ValidationProfile | None = None,
    rungs: Sequence[ValidationProfile] | None = None,
    always_simplify: bool = False,
    allow_partial: bool = True,
) -> list[SimplifyResult]:
    """Simplify each sentence, batching analysis, generation and validation."""
    explicit_profiles = (
        tuple(rungs)
        if rungs is not None
        else ((profile,) if profile is not None else None)
    )
    if tools is None:
        fb_whitelist = explicit_profiles[-1].whitelist if explicit_profiles else None
        tools = real_ladder_tools(whitelist=fb_whitelist)

    active_profiles = explicit_profiles or (default_profile(tools.whitelist),)
    use_profile_path = (
        explicit_profiles is not None and tools.similarity_function is not None
    )
    analyzed = tools.analyze_function(sentences)
    needing = [
        True
        if always_simplify
        else needs_simplifying(sentence, profile=active_profiles[0])
        for sentence in analyzed
    ]
    analyzed_cands_list, legacy_verdicts_list = gather_model_evidence(
        analyzed, needing, generator, tools, use_profile_path
    )
    analyzed_iter = iter(analyzed_cands_list)
    verdicts_iter = iter(legacy_verdicts_list)
    nli_fn = tools.nli_function
    if nli_fn is not None:
        raw_nli = nli_fn
        nli_cache: dict[tuple[str, str], NLIScore] = {}

        def cached_nli(pairs: list[tuple[str, str]]) -> list[NLIScore]:
            missing = [pair for pair in dict.fromkeys(pairs) if pair not in nli_cache]
            if missing:
                for pair, score in zip(missing, raw_nli(missing), strict=True):
                    nli_cache[pair] = score
            return [nli_cache[pair] for pair in pairs]

        nli_fn = cached_nli

    evidence = []
    for index, (sentence, need) in enumerate(zip(analyzed, needing, strict=True)):
        evidence.append(
            Evidence(
                sentence=sentence,
                needs_simplifying=need,
                model_verdicts=next(verdicts_iter) if need else [],
                model_analyzed=next(analyzed_iter) if need else [],
                prev_context=sentences[index - 1] if index > 0 else "",
            )
        )
    evidence = add_fallback(
        evidence,
        tools,
        active_profiles,
        use_profile_path,
        nli_function=nli_fn,
    )
    return [
        choose_output(
            item,
            tools.whitelist,
            profiles=active_profiles,
            lemma_ranks=tools.lemma_ranks,
            record_rung=explicit_profiles is not None,
            allow_partial=allow_partial,
            nli_function=nli_fn,
            run_nli=tools.run_nli,
        )
        for item in evidence
    ]


def simplify(
    sentence: str,
    generator: Generator,
    tools: LadderTools | None = None,
    profile: ValidationProfile | None = None,
    rungs: Sequence[ValidationProfile] | None = None,
    always_simplify: bool = False,
    allow_partial: bool = True,
) -> SimplifyResult:
    """Simplify one sentence. Use simplify_many for more than a few."""
    return simplify_many(
        [sentence],
        generator,
        tools,
        profile=profile,
        rungs=rungs,
        always_simplify=always_simplify,
        allow_partial=allow_partial,
    )[0]


def real_ladder_tools(
    whitelist: frozenset[str] | None = None,
    use_nli: bool | None = None,
    run_nli: str = "always",
) -> LadderTools:
    """Return the ladder tools backed by the real models and data files."""
    active_whitelist = load_whitelist() if whitelist is None else whitelist
    fallback_tools = real_fallback_tools(whitelist=active_whitelist)
    enable_nli = (
        (FACTUALITY_NLI_DIR / "config.json").exists() if use_nli is None else use_nli
    )
    nli_fn = get_nli_verifier().score_pairs if enable_nli else None
    return LadderTools(
        analyze_function=lambda texts: analyze(texts, show_progress=False),
        validate_function=lambda pairs, wl=active_whitelist: validate_many(
            pairs,
            whitelist=wl,
            nli_function=nli_fn,
            run_nli=run_nli,
        ),
        fallback_function=lambda s: substitute_hard_words(s, fallback_tools),
        whitelist=active_whitelist,
        similarity_function=labse_similarities,
        lemma_ranks=load_lemma_ranks(),
        nli_function=nli_fn,
        run_nli=run_nli,
    )


# --- Choosing a generator ------------------------------------------------------------

GENERATOR_NAMES = ("local_llm", "gguf", "none")


def sentence_hard_words(sentence: str) -> list[str]:
    """Return the sentence's off-list lemmas (for the local LLM's second attempt)."""
    analyzed = analyze([sentence], show_progress=False)[0]
    return offlist_lemmas(analyzed, load_whitelist())


def build_generator(
    name: str, model_dir=None, llm_4bit: bool = False, gguf_path=None
) -> Generator:
    """Return the named generator. In rehearsal, local_llm is the fake one."""
    from hebsimp.config import NEWS_GGUF_DEFAULT_PATH, REHEARSAL
    from hebsimp.generators import NoGenerator

    if name == "none":
        return NoGenerator()
    if name == "local_llm":
        if REHEARSAL:
            from hebsimp.fakes import FakeLocalLLM

            return FakeLocalLLM()
        from hebsimp.local_llm_generator import LocalLLMGenerator

        return LocalLLMGenerator.load(sentence_hard_words, load_in_4bit=llm_4bit)
    if name == "gguf":
        if REHEARSAL:
            from hebsimp.fakes import FakeLocalLLM

            return FakeLocalLLM()
        from hebsimp.local_llm_generator import LlamaCppGenerator

        return LlamaCppGenerator.load(
            gguf_path or NEWS_GGUF_DEFAULT_PATH, sentence_hard_words
        )
    raise ValueError(f"Unknown generator {name!r}; use one of {GENERATOR_NAMES}.")
