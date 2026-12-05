"""Comprehensive offline evaluation for unified 1.7B vs v1 1.7B and DictaLM-2.0-7B.

Evaluates on held-out article-isolated splits (data/multitask_test.jsonl):
1. `simplify` (179 rows across a1-c1): Unified 1.7B vs v1 1.7B
   + 30 shared sentences across all 5 levels for monotonicity calibration.
2. `unpack` (78 rows across a1-c1): Unified 1.7B vs DictaLM-2.0-7B
   with Stage 1 circumlocution_profile(level) + Factuality NLI.
3. `word` (98 rows across a1-c1): Unified 1.7B vs DictaLM-2.0-7B
   with check_word_circumlocution, gloss lemma rank, and morphology check.

Writes reports/unified_1.7b_eval.md (including side-by-side samples).

Usage:
    HF_HUB_OFFLINE=1 uv run python scripts/eval_multitask.py
    HF_HUB_OFFLINE=1 uv run python scripts/eval_multitask.py --7b-limit 40
"""

from __future__ import annotations

import gc
import os
import random
import statistics
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

from hebsimp.circ_pipeline import check_word_circumlocution, splice_word_replacement
from hebsimp.circumlocution import (
    CircumlocutionModel,
    StudentCircumlocutionModel,
)
from hebsimp.cli import make_parser, write_report
from hebsimp.config import (
    CIRCUMLOCUTION_GGUF_DEFAULT_PATH,
    DATA_DIR,
    FIXTURES_DIR,
    NEWS_GGUF_DEFAULT_PATH,
    RANDOM_SEED,
)
from hebsimp.hebrew_text import count_words, split_sentences
from hebsimp.jsonl_io import read_jsonl
from hebsimp.local_llm_generator import LlamaCppGenerator
from hebsimp.nli import get_nli_verifier
from hebsimp.records import AnalyzedSentence
from hebsimp.server import SimplifierService
from hebsimp.simplifier import UNKNOWN_LEMMA_RANK, LadderTools, real_ladder_tools
from hebsimp.substitutor import SubstitutionResult
from hebsimp.syntax import measure_syntax
from hebsimp.validator import (
    check_pair,
    circumlocution_profile,
    offlist_lemmas,
    profile_by_name,
    profiles_for_level,
)
from hebsimp.whitelist import countable_lemma, load_lemma_ranks

LEVELS = ("a1", "a2", "b1", "b2", "c1")


def _mean_lemma_rank(analyzed: AnalyzedSentence, ranks: dict[str, int]) -> float:
    vals = [
        ranks.get(lemma, UNKNOWN_LEMMA_RANK)
        for tok in analyzed.tokens
        if (lemma := countable_lemma(tok)) is not None
    ]
    return statistics.mean(vals) if vals else 0.0


def _make_service(
    gen: LlamaCppGenerator,
    tools: LadderTools,
    circ: Any | None,
) -> SimplifierService:
    return SimplifierService(
        generator=gen,
        tools=tools,
        rungs=None,
        circumlocution=circ,
        cache_path=None,
        allow_partial=False,
    )


def _eval_simplify(
    name: str,
    svc: SimplifierService,
    rows: list[dict[str, Any]],
    tools: LadderTools,
    ranks: dict[str, int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate Pass 1 simplify across levels on held-out test rows."""
    by_level: dict[str, list[dict[str, Any]]] = {lv: [] for lv in LEVELS}
    for r in rows:
        by_level.setdefault(r["level"], []).append(r)

    summary_rows: list[dict[str, Any]] = []
    per_item: list[dict[str, Any]] = []
    for lv in LEVELS:
        lv_rows = by_level.get(lv, [])
        if not lv_rows:
            continue
        target_prof = profile_by_name(lv)
        texts = [r["source"] for r in lv_rows]
        t0 = time.perf_counter()
        outputs = svc.simplify_texts(texts, level=lv, pass_num=1)
        elapsed = time.perf_counter() - t0

        out_texts = [o["text"] for o in outputs]
        src_a = tools.analyze_function(texts)
        out_a = tools.analyze_function(out_texts)
        assert tools.similarity_function is not None
        sims = tools.similarity_function(texts, out_texts)
        assert tools.nli_function is not None
        nli_scores = tools.nli_function(list(zip(texts, out_texts, strict=True)))

        paths: Counter[str] = Counter()
        rungs: Counter[str] = Counter()
        off_src = []
        off_out = []
        out_ranks = []
        out_wps = []
        out_sub = []
        out_smix = []
        out_depth = []
        out_pass = []
        out_clit = []
        out_lit = []
        nli_ok = 0

        for r, out_obj, sa, oa, sim, nli in zip(
            lv_rows, outputs, src_a, out_a, sims, nli_scores, strict=True
        ):
            sent_info = out_obj["sentences"][0] if out_obj["sentences"] else {}
            path = sent_info.get("path", "UNKNOWN")
            rung = sent_info.get("rung") or "-"
            paths[path] += 1
            rungs[rung] += 1
            off_src.append(len(offlist_lemmas(sa, target_prof.whitelist)))
            off_out.append(len(offlist_lemmas(oa, target_prof.whitelist)))
            out_ranks.append(_mean_lemma_rank(oa, ranks))
            sents = split_sentences(out_obj["text"]) or [out_obj["text"]]
            out_wps.append(statistics.mean(count_words(s) for s in sents))
            syn = measure_syntax(oa)
            out_sub.append(syn.subclauses_per_sent)
            out_smix.append(syn.smixut_per_sent)
            out_depth.append(syn.max_tree_depth)
            out_pass.append(syn.passives_per_sent)
            out_clit.append(syn.bound_clitics_per_sent)
            out_lit.append(syn.literary_per_sent)
            if nli.entailment >= 0.5 and nli.contradiction < 0.5:
                nli_ok += 1
            per_item.append(
                {
                    "id": r["id"],
                    "level": lv,
                    "source": r["source"],
                    "output": out_obj["text"],
                    "path": path,
                    "rung": rung,
                    "sim": sim,
                    "entail": nli.entailment,
                }
            )

        n = len(lv_rows)
        summary_rows.append(
            {
                "model": name,
                "level": lv,
                "n": n,
                "model_pct": paths["MODEL"] / n,
                "simple_pct": paths["ALREADY_SIMPLE"] / n,
                "unchanged_pct": paths["UNCHANGED"] / n,
                "target_rung_pct": rungs[lv] / n,
                "offlist_src": statistics.mean(off_src),
                "offlist_out": statistics.mean(off_out),
                "mean_rank": statistics.mean(out_ranks),
                "wps": statistics.mean(out_wps),
                "sub_s": statistics.mean(out_sub),
                "smix_s": statistics.mean(out_smix),
                "depth": statistics.mean(out_depth),
                "pass_s": statistics.mean(out_pass),
                "clit_s": statistics.mean(out_clit),
                "lit_s": statistics.mean(out_lit),
                "sim": statistics.mean(sims),
                "nli_pct": nli_ok / n,
                "ms_per_sent": (elapsed / n) * 1000,
            }
        )
    return summary_rows, per_item


def _eval_monotonicity(
    svc: SimplifierService,
    sources: list[str],
    tools: LadderTools,
    ranks: dict[str, int],
) -> list[dict[str, Any]]:
    """Run the exact same sources across A1-C1 to check monotonic gradient."""
    src_a = tools.analyze_function(sources)
    rows = []
    for lv in LEVELS:
        t0 = time.perf_counter()
        outs = svc.simplify_texts(sources, level=lv, pass_num=1)
        dt = time.perf_counter() - t0
        out_texts = [o["text"] for o in outs]
        out_a = tools.analyze_function(out_texts)
        wl_b1 = profile_by_name("b1").whitelist
        changed = sum(
            1 for s, o in zip(sources, out_texts, strict=True) if s.strip() != o.strip()
        )
        sents_counts = [len(split_sentences(o) or [o]) for o in out_texts]
        wps = [
            statistics.mean(count_words(x) for x in (split_sentences(o) or [o]))
            for o in out_texts
        ]
        off_b1 = [len(offlist_lemmas(oa, wl_b1)) for oa in out_a]
        src_off_b1 = statistics.mean(len(offlist_lemmas(sa, wl_b1)) for sa in src_a)
        mean_r = [_mean_lemma_rank(oa, ranks) for oa in out_a]
        syns = [measure_syntax(oa) for oa in out_a]
        rows.append(
            {
                "level": lv,
                "changed_pct": changed / len(sources),
                "sents": statistics.mean(sents_counts),
                "wps": statistics.mean(wps),
                "offlist_b1": statistics.mean(off_b1),
                "src_offlist_b1": src_off_b1,
                "mean_rank": statistics.mean(mean_r),
                "sub_s": statistics.mean(x.subclauses_per_sent for x in syns),
                "smix_s": statistics.mean(x.smixut_per_sent for x in syns),
                "depth": statistics.mean(x.max_tree_depth for x in syns),
                "pass_s": statistics.mean(x.passives_per_sent for x in syns),
                "clit_s": statistics.mean(x.bound_clitics_per_sent for x in syns),
                "lit_s": statistics.mean(x.literary_per_sent for x in syns),
                "ms": (dt / len(sources)) * 1000,
            }
        )
    return rows


def _eval_unpack(
    name: str,
    circ: Any,
    rows: list[dict[str, Any]],
    tools: LadderTools,
    ranks: dict[str, int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate Stage 1 circumlocute_sentence across A1-C1."""
    by_level: dict[str, list[dict[str, Any]]] = {lv: [] for lv in LEVELS}
    for r in rows:
        by_level.setdefault(r["level"], []).append(r)

    summary_rows: list[dict[str, Any]] = []
    per_item: list[dict[str, Any]] = []
    assert tools.similarity_function is not None
    for lv in LEVELS:
        lv_rows = by_level.get(lv, [])
        if not lv_rows:
            continue
        prof = circumlocution_profile(level=lv)
        wl_check = profile_by_name(lv).whitelist
        src_texts = [r["source"] for r in lv_rows]
        src_a = tools.analyze_function(src_texts)
        t0 = time.perf_counter()
        unpacked_texts: list[str] = []
        for r, sa in zip(lv_rows, src_a, strict=True):
            hard = offlist_lemmas(sa, prof.whitelist)
            unp = circ.circumlocute_sentence(
                r["source"],
                hard_words=hard,
                level=lv,
                prev_context=str(r.get("prev_context", "")),
            )
            unpacked_texts.append(unp)
        elapsed = time.perf_counter() - t0

        out_a = tools.analyze_function(unpacked_texts)
        sims = tools.similarity_function(src_texts, unpacked_texts)

        passed_n = 0
        fail_hist: Counter[str] = Counter()
        off_src = []
        off_out = []
        out_ranks = []
        sent_counts = []
        out_sub = []
        out_smix = []
        for r, sa, oa, unp, sim in zip(
            lv_rows, src_a, out_a, unpacked_texts, sims, strict=True
        ):
            verdict = check_pair(
                sa,
                oa,
                sim,
                profile=prof,
                prev_context=str(r.get("prev_context", "")),
                nli_function=tools.nli_function,
                run_nli="always",
            )
            if verdict.passed:
                passed_n += 1
            else:
                fail_hist.update(f.reason.value for f in verdict.failures)
            off_src.append(len(offlist_lemmas(sa, wl_check)))
            off_out.append(len(offlist_lemmas(oa, wl_check)))
            out_ranks.append(_mean_lemma_rank(oa, ranks))
            sent_counts.append(len(split_sentences(unp) or [unp]))
            syn = measure_syntax(oa)
            out_sub.append(syn.subclauses_per_sent)
            out_smix.append(syn.smixut_per_sent)
            per_item.append(
                {
                    "id": r["id"],
                    "level": lv,
                    "source": r["source"],
                    "output": unp,
                    "passed": verdict.passed,
                    "reasons": [f.reason.value for f in verdict.failures],
                    "sim": sim,
                }
            )

        n = len(lv_rows)
        top_fail = ", ".join(f"{k}:{v}" for k, v in fail_hist.most_common(3)) or "none"
        summary_rows.append(
            {
                "model": name,
                "level": lv,
                "n": n,
                "pass_pct": passed_n / n,
                "sents": statistics.mean(sent_counts),
                "offlist_src": statistics.mean(off_src),
                "offlist_out": statistics.mean(off_out),
                "mean_rank": statistics.mean(out_ranks),
                "sub_s": statistics.mean(out_sub),
                "smix_s": statistics.mean(out_smix),
                "sim": statistics.mean(sims),
                "ms": (elapsed / n) * 1000,
                "top_fails": top_fail,
            }
        )
    return summary_rows, per_item


def _has_morph_mismatch(
    src_a: AnalyzedSentence, spliced_a: AnalyzedSentence, target: str
) -> bool:
    """Check if target VERB tense/person was corrupted in the spliced sentence."""
    clean_t = target.strip(".,:;!?\"'()-")
    src_tok = next(
        (t for t in src_a.tokens if t.surface.strip(".,:;!?\"'()-") == clean_t),
        None,
    )
    if src_tok is None or src_tok.pos != "VERB":
        return False
    src_tense = src_tok.features.get("Tense")
    src_person = src_tok.features.get("Person")
    out_verbs = [t for t in spliced_a.tokens if t.pos == "VERB"]
    if not out_verbs:
        return True
    if src_tense and all(
        t.features.get("Tense") != src_tense
        for t in out_verbs
        if t.features.get("Tense")
    ):
        return True
    return src_person in ("1", "2") and not any(
        t.features.get("Person") == src_person for t in out_verbs
    )


def _eval_word(
    name: str,
    circ: Any,
    rows: list[dict[str, Any]],
    tools: LadderTools,
    ranks: dict[str, int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate 1-word contextual circumlocution across A1-C1."""
    by_level: dict[str, list[dict[str, Any]]] = {lv: [] for lv in LEVELS}
    for r in rows:
        by_level.setdefault(r["level"], []).append(r)

    summary_rows: list[dict[str, Any]] = []
    per_item: list[dict[str, Any]] = []
    assert tools.similarity_function is not None
    for lv in LEVELS:
        lv_rows = by_level.get(lv, [])
        if not lv_rows:
            continue
        t0 = time.perf_counter()
        results = []
        spliced_texts = []
        for r in lv_rows:
            res = circ.circumlocute_word(
                r["target"], context=r["sentence"], style="parenthesis", level=lv
            )
            results.append(res)
            spliced_texts.append(
                splice_word_replacement(r["sentence"], r["target"], res.replacement)
            )
        elapsed = time.perf_counter() - t0

        src_a = tools.analyze_function([r["sentence"] for r in lv_rows])
        spliced_a = tools.analyze_function(spliced_texts)
        gloss_a = tools.analyze_function([res.gloss for res in results])
        sims = tools.similarity_function(
            [r["sentence"] for r in lv_rows], spliced_texts
        )

        valid_n = 0
        morph_warn = 0
        fail_hist: Counter[str] = Counter()
        gloss_ranks = []
        gloss_wc = []

        for r, res, sa, spa, ga, sim in zip(
            lv_rows, results, src_a, spliced_a, gloss_a, sims, strict=True
        ):
            reasons = check_word_circumlocution(
                target=r["target"],
                target_rank=int(r["rank"]),
                level=lv,
                replace=res.replacement,
                gloss=res.gloss,
                spliced_similarity=sim,
                gloss_analyzed=ga,
                lemma_ranks=ranks,
                target_lemma=str(r.get("lemma", "")),
            )
            if not reasons:
                valid_n += 1
            else:
                fail_hist.update(reasons)
            if _has_morph_mismatch(sa, spa, r["target"]):
                morph_warn += 1
            gloss_ranks.append(_mean_lemma_rank(ga, ranks))
            gloss_wc.append(count_words(res.gloss))
            per_item.append(
                {
                    "id": r["id"],
                    "level": lv,
                    "target": r["target"],
                    "sentence": r["sentence"],
                    "replace": res.replacement,
                    "gloss": res.gloss,
                    "reasons": reasons,
                    "sim": sim,
                }
            )

        n = len(lv_rows)
        top_fail = ", ".join(f"{k}:{v}" for k, v in fail_hist.most_common(3)) or "none"
        summary_rows.append(
            {
                "model": name,
                "level": lv,
                "n": n,
                "pass_pct": valid_n / n,
                "echo_pct": fail_hist["ROOT_ECHO"] / n,
                "hard_pct": fail_hist["GLOSS_TOO_HARD"] / n,
                "morph_warn_pct": morph_warn / n,
                "gloss_words": statistics.mean(gloss_wc),
                "gloss_rank": statistics.mean(gloss_ranks),
                "sim": statistics.mean(sims),
                "ms": (elapsed / n) * 1000,
                "top_fails": top_fail,
            }
        )
    return summary_rows, per_item


def _stratified_cap(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    if limit <= 0 or len(rows) <= limit:
        return rows
    by_lv: dict[str, list[dict[str, Any]]] = {lv: [] for lv in LEVELS}
    for r in rows:
        by_lv.setdefault(r["level"], []).append(r)
    rng = random.Random(RANDOM_SEED)
    out: list[dict[str, Any]] = []
    per_lv = max(1, limit // len(LEVELS))
    for lv in LEVELS:
        bucket = list(by_lv.get(lv, []))
        rng.shuffle(bucket)
        out.extend(bucket[:per_lv])
    return out[:limit]


def main() -> None:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    parser = make_parser(__doc__)
    parser.add_argument(
        "--test-file", type=Path, default=DATA_DIR / "multitask_test.jsonl"
    )
    parser.add_argument("--unified-gguf", type=Path, default=NEWS_GGUF_DEFAULT_PATH)
    parser.add_argument(
        "--v1-gguf",
        type=Path,
        default=NEWS_GGUF_DEFAULT_PATH.with_name("hebsimp-news-q4_k_m.v1.bak"),
    )
    parser.add_argument(
        "--circ-7b-gguf", type=Path, default=CIRCUMLOCUTION_GGUF_DEFAULT_PATH
    )
    parser.add_argument(
        "--7b-limit",
        type=int,
        default=0,
        help="optional stratified cap for 7B baseline (0 = all test items)",
    )
    parser.add_argument(
        "--cefr-suite",
        type=Path,
        default=FIXTURES_DIR / "cefr_diagnostic.jsonl",
        help="optional external CEFR diagnostic fixture JSONL",
    )
    parser.add_argument("--skip-v1", action="store_true")
    parser.add_argument("--skip-7b", action="store_true")
    parser.add_argument("--report-name", default="unified_1.7b_eval.md")
    args = parser.parse_args()

    rows = read_jsonl(args.test_file)
    simp_rows = [r for r in rows if r.get("task", "simplify") == "simplify"]
    unpack_rows = [r for r in rows if r.get("task") == "unpack"]
    word_rows = [r for r in rows if r.get("task") == "word"]
    print(
        f"Loaded held-out test set: simplify={len(simp_rows)}, "
        f"unpack={len(unpack_rows)}, word={len(word_rows)}"
    )

    default_rungs = profiles_for_level("light")
    base_tools = real_ladder_tools(
        whitelist=default_rungs[-1].whitelist, use_nli=True, run_nli="always"
    )
    ranks = load_lemma_ranks()
    nli_fn = get_nli_verifier().score_pairs
    lemma_cache: dict[str, list[str]] = {}
    base_analyze = base_tools.analyze_function

    def cached_analyze(texts: list[str]) -> list[AnalyzedSentence]:
        res = base_analyze(texts)
        for item in res:
            lemma_cache[item.text] = offlist_lemmas(item, base_tools.whitelist)
        return res

    tools = LadderTools(
        analyze_function=cached_analyze,
        validate_function=base_tools.validate_function,
        fallback_function=lambda s: SubstitutionResult(s.text, [], []),
        whitelist=base_tools.whitelist,
        similarity_function=base_tools.similarity_function,
        lemma_ranks=ranks,
        nli_function=nli_fn,
        run_nli="always",
    )

    def fast_hard_words(sentence: str) -> list[str]:
        if sentence in lemma_cache:
            return lemma_cache[sentence]
        return offlist_lemmas(cached_analyze([sentence])[0], base_tools.whitelist)

    # Warm validators once.
    tools.analyze_function(["שלום."])
    assert tools.similarity_function is not None
    tools.similarity_function(["שלום."], ["שלום."])
    nli_fn([("שלום.", "שלום.")])

    # 1. Unified 1.7B evaluation.
    print("\n[1/3] Evaluating Unified 1.7B...")
    gen_u = LlamaCppGenerator.load(args.unified_gguf, fast_hard_words)
    circ_u = StudentCircumlocutionModel(gen_u)
    svc_u = _make_service(gen_u, tools, circ_u)

    simp_u_sum, simp_u_items = _eval_simplify(
        "Unified-1.7B", svc_u, simp_rows, tools, ranks
    )
    rng = random.Random(RANDOM_SEED)
    mono_pool = [r["source"] for r in simp_rows]
    rng.shuffle(mono_pool)
    mono_rows = _eval_monotonicity(svc_u, mono_pool[:30], tools, ranks)
    unpack_u_sum, unpack_u_items = _eval_unpack(
        "Unified-1.7B", circ_u, unpack_rows, tools, ranks
    )
    word_u_sum, word_u_items = _eval_word(
        "Unified-1.7B", circ_u, word_rows, tools, ranks
    )
    cefr_u_sum: list[dict[str, Any]] = []
    cefr_u_items: list[dict[str, Any]] = []
    if args.cefr_suite and args.cefr_suite.exists():
        cefr_raw = read_jsonl(args.cefr_suite)
        cefr_expanded = [
            {"id": r["id"], "level": lv, "source": r["source"]}
            for r in cefr_raw
            for lv in LEVELS
        ]
        cefr_u_sum, cefr_u_items = _eval_simplify(
            "CEFR-Suite", svc_u, cefr_expanded, tools, ranks
        )
    del svc_u, circ_u, gen_u
    gc.collect()

    # 2. v1 1.7B regression evaluation on simplify.
    simp_v1_sum: list[dict[str, Any]] = []
    simp_v1_items: list[dict[str, Any]] = []
    if not args.skip_v1 and args.v1_gguf.exists():
        print("\n[2/3] Evaluating v1 1.7B on simplify...")
        gen_v1_raw = LlamaCppGenerator.load(args.v1_gguf, fast_hard_words)
        gen_v1 = replace(
            gen_v1_raw,
            supported_levels=frozenset({"a1", "a2", "b1", "b2"}),
            supported_tasks=frozenset({"simplify"}),
        )
        svc_v1 = _make_service(gen_v1, tools, None)
        simp_v1_sum, simp_v1_items = _eval_simplify(
            "v1-1.7B", svc_v1, simp_rows, tools, ranks
        )
        del svc_v1, gen_v1, gen_v1_raw
        gc.collect()

    # 3. 7B baseline evaluation on unpack + word.
    unpack_7b_sum: list[dict[str, Any]] = []
    unpack_7b_items: list[dict[str, Any]] = []
    word_7b_sum: list[dict[str, Any]] = []
    word_7b_items: list[dict[str, Any]] = []
    unpack_eval_set = _stratified_cap(unpack_rows, args.__dict__["7b_limit"])
    word_eval_set = _stratified_cap(word_rows, args.__dict__["7b_limit"])
    if not args.skip_7b and args.circ_7b_gguf.exists():
        print(
            f"\n[3/3] Evaluating DictaLM-2.0-7B on "
            f"{len(unpack_eval_set)} unpack + {len(word_eval_set)} word..."
        )
        circ_7 = CircumlocutionModel.load(args.circ_7b_gguf)
        unpack_7b_sum, unpack_7b_items = _eval_unpack(
            "DictaLM-7B", circ_7, unpack_eval_set, tools, ranks
        )
        word_7b_sum, word_7b_items = _eval_word(
            "DictaLM-7B", circ_7, word_eval_set, tools, ranks
        )
        del circ_7
        gc.collect()

    # Build report.
    lines: list[str] = [
        "# Unified 1.7B Comprehensive Offline Evaluation",
        "",
        f"Evaluated on `{args.test_file}` (`simplify={len(simp_rows)}`, "
        f"`unpack={len(unpack_rows)}`, `word={len(word_rows)}`) with Tier 0 + "
        f"Tier 1 `models/factuality_nli/` (`run_nli='always'`).",
        "",
        "## 1. Pass 1 `simplify`: Unified 1.7B vs v1 1.7B",
        "",
        "| Model | Level | N | MODEL% | Simple% | Unch% | StrictRung% | "
        "OffSrc->Out | MeanRank | WPS | SubCl/s | Smix/s | Pass/s | Clit/s | "
        "Lit/s | Depth | LaBSE | NLI% | ms/sent |",
        "|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in simp_u_sum + simp_v1_sum:
        off_str = f"{r['offlist_src']:.1f}->{r['offlist_out']:.1f}"
        lines.append(
            f"| {r['model']} | {r['level']} | {r['n']} | {r['model_pct']:.1%} | "
            f"{r['simple_pct']:.1%} | {r['unchanged_pct']:.1%} | "
            f"{r['target_rung_pct']:.1%} | {off_str} | "
            f"{r['mean_rank']:.0f} | {r['wps']:.1f} | {r['sub_s']:.2f} | "
            f"{r['smix_s']:.2f} | {r['pass_s']:.2f} | {r['clit_s']:.2f} | "
            f"{r['lit_s']:.2f} | {r['depth']:.1f} | {r['sim']:.3f} | "
            f"{r['nli_pct']:.1%} | {r['ms_per_sent']:.0f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Same-30-Sentence Calibration (`Unified 1.7B`, A1 -> C1)",
            "",
            "| Level | Changed% | Avg Sents | Avg Words/Sent | "
            "Off-B1 (Src->Out) | Mean Lemma Rank | SubCl/s | Smix/s | "
            "Pass/s | Clit/s | Lit/s | Depth | ms/sent |",
            "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in mono_rows:
        lines.append(
            f"| {r['level']} | {r['changed_pct']:.1%} | {r['sents']:.2f} | "
            f"{r['wps']:.1f} | {r['src_offlist_b1']:.1f}->{r['offlist_b1']:.1f} | "
            f"{r['mean_rank']:.0f} | {r['sub_s']:.2f} | {r['smix_s']:.2f} | "
            f"{r['pass_s']:.2f} | {r['clit_s']:.2f} | {r['lit_s']:.2f} | "
            f"{r['depth']:.1f} | {r['ms']:.0f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Pass 2+ `unpack`: Unified 1.7B vs DictaLM-2.0-7B",
            "",
            "| Model | Level | N | Pass% | Avg Sents | OffSrc->Out | "
            "MeanRank | SubCl/s | Smix/s | LaBSE | ms/sent | Top Fails |",
            "|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for r in unpack_u_sum + unpack_7b_sum:
        off_str = f"{r['offlist_src']:.1f}->{r['offlist_out']:.1f}"
        lines.append(
            f"| {r['model']} | {r['level']} | {r['n']} | {r['pass_pct']:.1%} | "
            f"{r['sents']:.2f} | {off_str} | {r['mean_rank']:.0f} | "
            f"{r['sub_s']:.2f} | {r['smix_s']:.2f} | {r['sim']:.3f} | "
            f"{r['ms']:.0f} | {r['top_fails']} |"
        )

    lines.extend(
        [
            "",
            "## 4. 1-Word `word` Circumlocution: Unified 1.7B vs DictaLM-2.0-7B",
            "",
            "| Model | Level | N | Pass% | Echo% | HardGloss% | "
            "VerbMorphWarn% | GlossWords | GlossRank | SplicedLaBSE | "
            "ms/word | Top Fails |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for r in word_u_sum + word_7b_sum:
        lines.append(
            f"| {r['model']} | {r['level']} | {r['n']} | {r['pass_pct']:.1%} | "
            f"{r['echo_pct']:.1%} | {r['hard_pct']:.1%} | {r['morph_warn_pct']:.1%} | "
            f"{r['gloss_words']:.1f} | {r['gloss_rank']:.0f} | {r['sim']:.3f} | "
            f"{r['ms']:.0f} | {r['top_fails']} |"
        )

    # Side-by-side samples (matched by (id, level)).
    v1_map = {(x["id"], x["level"]): x for x in simp_v1_items}
    u7_map = {(x["id"], x["level"]): x for x in unpack_7b_items}
    w7_map = {(x["id"], x["level"]): x for x in word_7b_items}

    lines.extend(["", "## 5. Side-by-Side Unseen Samples", "", "### `simplify`"])
    sample_simp = []
    for lv in LEVELS:
        cand = [
            x
            for x in simp_u_items
            if x["level"] == lv and x["path"] != "ALREADY_SIMPLE"
        ]
        if cand:
            sample_simp.append(cand[0])
    for item in sample_simp:
        v1_it = v1_map.get((item["id"], item["level"]))
        u_tag = f"{item['path']}/{item['rung']}, sim={item['sim']:.3f}"
        lines.append(f"- **[{item['level']}] Src:** {item['source']}")
        lines.append(f"  - **Unified (`{u_tag}`):** {item['output']}")
        if v1_it:
            v_tag = f"{v1_it['path']}/{v1_it['rung']}, sim={v1_it['sim']:.3f}"
            lines.append(f"  - **v1 (`{v_tag}`):** {v1_it['output']}")

    lines.extend(["", "### `unpack`"])
    for lv in LEVELS:
        cand = [x for x in unpack_u_items if x["level"] == lv]
        if not cand:
            continue
        item = cand[0]
        b_it = u7_map.get((item["id"], item["level"]))
        lines.append(f"- **[{item['level']}] Src:** {item['source']}")
        lines.append(
            f"  - **Unified (`pass={item['passed']}`, sim={item['sim']:.3f}):** "
            f"{item['output']}"
        )
        if b_it:
            lines.append(
                f"  - **7B (`pass={b_it['passed']}`, sim={b_it['sim']:.3f}):** "
                f"{b_it['output']}"
            )

    lines.extend(["", "### `word`"])
    for lv in LEVELS:
        cand = [x for x in word_u_items if x["level"] == lv]
        if not cand:
            continue
        item = cand[0]
        w_it = w7_map.get((item["id"], item["level"]))
        lines.append(
            f"- **[{item['level']}] `{item['target']}`** in: {item['sentence']}"
        )
        lines.append(
            f"  - **Unified (`reasons={item['reasons']}`, sim={item['sim']:.3f}):** "
            f"rep=`{item['replace']}` | gloss=`{item['gloss']}`"
        )
        if w_it:
            lines.append(
                f"  - **7B (`reasons={w_it['reasons']}`, sim={w_it['sim']:.3f}):** "
                f"rep=`{w_it['replace']}` | gloss=`{w_it['gloss']}`"
            )

    if cefr_u_sum:
        lines.extend(
            [
                "",
                "## 6. External CEFR Diagnostic Suite "
                "(`A1` -> `C1`, same 20 sentences)",
                "",
                "| Level | N | MODEL% | Simple% | Unch% | StrictRung% | "
                "OffSrc->Out | MeanRank | WPS | SubCl/s | Smix/s | Pass/s | "
                "Clit/s | Lit/s | Depth | LaBSE | NLI% | ms/sent |",
                "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in cefr_u_sum:
            off_str = f"{r['offlist_src']:.1f}->{r['offlist_out']:.1f}"
            lines.append(
                f"| {r['level']} | {r['n']} | {r['model_pct']:.1%} | "
                f"{r['simple_pct']:.1%} | {r['unchanged_pct']:.1%} | "
                f"{r['target_rung_pct']:.1%} | {off_str} | "
                f"{r['mean_rank']:.0f} | {r['wps']:.1f} | {r['sub_s']:.2f} | "
                f"{r['smix_s']:.2f} | {r['pass_s']:.2f} | {r['clit_s']:.2f} | "
                f"{r['lit_s']:.2f} | {r['depth']:.1f} | {r['sim']:.3f} | "
                f"{r['nli_pct']:.1%} | {r['ms_per_sent']:.0f} |"
            )
        sample_ids = ("cefr-01", "cefr-02", "cefr-07")
        by_cid = {(x["id"], x["level"]): x for x in cefr_u_items}
        lines.extend(["", "### CEFR Suite Sample Outputs"])
        for cid in sample_ids:
            first = by_cid.get((cid, "a1"))
            if not first:
                continue
            lines.append(f"- **[{cid}] Src:** {first['source']}")
            for lv in LEVELS:
                it = by_cid.get((cid, lv))
                if it:
                    tag = f"{it['path']}/{it['rung']}, sim={it['sim']:.3f}"
                    lines.append(f"  - **{lv} (`{tag}`):** {it['output']}")

    print("\n".join(lines[:60]))
    write_report(args.report_name, lines)


if __name__ == "__main__":
    main()
