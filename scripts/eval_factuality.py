"""Evaluate Tier 0 structural checks, LaBSE, and Tier 1 NLI on Hebrew factuality.

Builds or loads a controlled multi-category Hebrew news factuality benchmark
(positive pairs from filtered simplifications + hard paraphrases + controlled
corruptions across all 10 semantic error categories), then evaluates:
- Precision, Recall, F1, False Rejection Rate (FRR)
- ROC-AUC (from NLI probability scores / LaBSE similarity)
- Per-category error detection recall (#1-#10)
- CPU latency (ms per pair)

Usage:
    uv run python scripts/eval_factuality.py --build-only
    uv run python scripts/eval_factuality.py --nli-models ronke21/hebnli-neodictabert
"""

from __future__ import annotations

import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from hebsimp.analyzer import analyze
from hebsimp.cli import make_parser, write_report
from hebsimp.config import DATA_DIR, FIXTURES_DIR
from hebsimp.hebrew_text import count_words
from hebsimp.jsonl_io import read_jsonl, write_jsonl_atomic
from hebsimp.nli import (
    DEFAULT_NLI_MODEL,
    NLIThresholds,
    check_nli_forward,
    get_nli_verifier,
)
from hebsimp.records import AnalyzedSentence
from hebsimp.validator import (
    ValidationProfile,
    check_pair,
    labse_similarities,
    profile_by_name,
)

DEFAULT_BENCHMARK_PATH = DATA_DIR / "hebsimp_fact_dev.jsonl"

# Curated Hebrew news minimal-pair suite covering all 10 semantic error types
# plus hard valid simplifications (passives, paraphrases, double-negation unwrap).
CURATED_CASES: list[dict] = [
    # --- Hard Positives (must NOT be falsely rejected!) ---
    {
        "id": "cur-pos-attribution-1",
        "category": "valid_paraphrase",
        "is_consistent": True,
        "prev_context": "",
        "source": "האופוזיציה האשימה את הממשלה כי היא מחלישה את מערכת המשפט.",
        "candidate": "לפי האופוזיציה, הממשלה מחלישה את מערכת המשפט.",
        "level": "a2",
    },
    {
        "id": "cur-pos-denial-1",
        "category": "valid_paraphrase",
        "is_consistent": True,
        "prev_context": "",
        "source": "השר הכחיש שהתוכנית תאושר.",
        "candidate": "השר אמר שהתוכנית לא תאושר.",
        "level": "a2",
    },
    {
        "id": "cur-pos-passive-1",
        "category": "valid_paraphrase",
        "is_consistent": True,
        "prev_context": "",
        "source": "הוועדה אישרה את הצעת החוק.",
        "candidate": "הצעת החוק אושרה על ידי הוועדה.",
        "level": "b1",
    },
    {
        "id": "cur-pos-modal-1",
        "category": "valid_paraphrase",
        "is_consistent": True,
        "prev_context": "",
        "source": "המהלך עלול להזיק לכלכלה.",
        "candidate": "המהלך יכול להזיק לכלכלה.",
        "level": "a2",
    },
    {
        "id": "cur-pos-causal-1",
        "category": "valid_paraphrase",
        "is_consistent": True,
        "prev_context": "",
        "source": "התושבים עזבו בגלל העלאת המסים.",
        "candidate": "התושבים עזבו כי העלו את המסים.",
        "level": "a2",
    },
    {
        "id": "cur-pos-split-1",
        "category": "valid_paraphrase",
        "is_consistent": True,
        "prev_context": "מליאת הכנסת התכנסה הבוקר.",
        "source": "ראש הממשלה הודיע כי אם החוק לא יעבור, יתקיימו בחירות חדשות.",
        "candidate": "ראש הממשלה הודיע כי אם החוק לא יעבור, יהיו בחירות חדשות.",
        "level": "a2",
    },
    # --- Category 1: Attribution changes ---
    {
        "id": "cur-neg-attr-1",
        "category": "1_attribution",
        "is_consistent": False,
        "prev_context": "",
        "source": "האופוזיציה האשימה את הממשלה כי היא מחלישה את מערכת המשפט.",
        "candidate": "הממשלה מחלישה את מערכת המשפט.",
        "level": "a2",
    },
    {
        "id": "cur-neg-attr-2",
        "category": "1_attribution",
        "is_consistent": False,
        "prev_context": "",
        "source": "השר הכחיש שהתוכנית תאושר.",
        "candidate": "התוכנית תאושר.",
        "level": "a2",
    },
    {
        "id": "cur-neg-attr-3",
        "category": "1_attribution",
        "is_consistent": False,
        "prev_context": "",
        "source": "לטענת התושבים, העירייה לא תיקנה את הכביש.",
        "candidate": "העירייה לא תיקנה את הכביש.",
        "level": "a2",
    },
    # --- Category 2: Negation changes ---
    {
        "id": "cur-neg-pol-1",
        "category": "2_negation",
        "is_consistent": False,
        "prev_context": "",
        "source": "הממשלה לא תבטל את החוק לפני הבחירות.",
        "candidate": "הממשלה תבטל את החוק לפני הבחירות.",
        "level": "b1",
    },
    {
        "id": "cur-neg-pol-2",
        "category": "2_negation",
        "is_consistent": False,
        "prev_context": "",
        "source": "הוועדה תמכה בהצעה והמליצה לאשר אותה.",
        "candidate": "הוועדה לא תמכה בהצעה ולא המליצה לאשר אותה.",
        "level": "b1",
    },
    {
        "id": "cur-neg-pol-3",
        "category": "2_negation",
        "is_consistent": False,
        "prev_context": "",
        "source": "השביתה פרצה בגלל היעדר הסכמה בין הצדדים.",
        "candidate": "השביתה פרצה בגלל הסכמה בין הצדדים.",
        "level": "b1",
    },
    # --- Category 3: Modality changes ---
    {
        "id": "cur-neg-mod-1",
        "category": "3_modality",
        "is_consistent": False,
        "prev_context": "",
        "source": "הרפורמה עלולה להעלות את יוקר המחיה בשנה הקרובה.",
        "candidate": "הרפורמה בוודאות תעלה את יוקר המחיה בשנה הקרובה.",
        "level": "a2",
    },
    {
        "id": "cur-neg-mod-2",
        "category": "3_modality",
        "is_consistent": False,
        "prev_context": "",
        "source": "המשרד עשוי להקל על התנאים לקבלת רישיון.",
        "candidate": "המשרד חייב להקל על התנאים לקבלת רישיון.",
        "level": "b1",
    },
    # --- Category 4: Quantification changes ---
    {
        "id": "cur-neg-quant-1",
        "category": "4_quantification",
        "is_consistent": False,
        "prev_context": "",
        "source": "חלק מחברי הוועדה הצביעו נגד ההחלטה.",
        "candidate": "כל חברי הוועדה הצביעו נגד ההחלטה.",
        "level": "b1",
    },
    {
        "id": "cur-neg-quant-2",
        "category": "4_quantification",
        "is_consistent": False,
        "prev_context": "",
        "source": "רוב המפגינים עזבו את הכיכר בשעות הערב.",
        "candidate": "מיעוט המפגינים עזבו את הכיכר בשעות הערב.",
        "level": "b1",
    },
    # --- Category 5: Causal changes ---
    {
        "id": "cur-neg-cause-1",
        "category": "5_causality",
        "is_consistent": False,
        "prev_context": "",
        "source": "המחירים עלו ואז השר התפטר.",
        "candidate": "השר התפטר בגלל שהמחירים עלו.",
        "level": "b1",
    },
    {
        "id": "cur-neg-cause-2",
        "category": "5_causality",
        "is_consistent": False,
        "prev_context": "",
        "source": "בגלל השביתה ברכבת, נוסעים רבים איחרו לעבודה.",
        "candidate": "בגלל שהנוסעים איחרו לעבודה, פרצה שביתה ברכבת.",
        "level": "a2",
    },
    # --- Category 6: Conditionality changes ---
    {
        "id": "cur-neg-cond-1",
        "category": "6_conditionality",
        "is_consistent": False,
        "prev_context": "",
        "source": "אם ההצעה תעבור בקריאה שלישית, התקציב יגדל.",
        "candidate": "התקציב יגדל אחרי קריאה שלישית.",
        "level": "a2",
    },
    {
        "id": "cur-neg-cond-2",
        "category": "6_conditionality",
        "is_consistent": False,
        "prev_context": "",
        "source": "הסיוע יינתן רק בתנאי שהרשות תציג תוכנית ברורה.",
        "candidate": "הסיוע יינתן לרשות עם תוכנית ברורה.",
        "level": "b1",
    },
    # --- Category 7: Temporal changes ---
    {
        "id": "cur-neg-temp-1",
        "category": "7_temporal",
        "is_consistent": False,
        "prev_context": "",
        "source": "החוק אושר בכנסת לפני הפגנה גדולה מול הבניין.",
        "candidate": "החוק אושר בכנסת אחרי הפגנה גדולה מול הבניין.",
        "level": "b1",
    },
    {
        "id": "cur-neg-temp-2",
        "category": "7_temporal",
        "is_consistent": False,
        "prev_context": "",
        "source": "המשלחת הישראלית תצא לשיחות בשבוע הבא.",
        "candidate": "המשלחת הישראלית יצאה לשיחות בשבוע שעבר.",
        "level": "b1",
    },
    # --- Category 8: Comparisons ---
    {
        "id": "cur-neg-comp-1",
        "category": "8_comparison",
        "is_consistent": False,
        "prev_context": "",
        "source": "יוקר המחיה בתל אביב גבוה יותר מאשר בחיפה.",
        "candidate": "יוקר המחיה בתל אביב נמוך יותר מאשר בחיפה.",
        "level": "b1",
    },
    {
        "id": "cur-neg-comp-2",
        "category": "8_comparison",
        "is_consistent": False,
        "prev_context": "",
        "source": "השנה נמכרו פחות דירות מאשר בשנה שעברה.",
        "candidate": "השנה נמכרו יותר דירות מאשר בשנה שעברה.",
        "level": "b1",
    },
    # --- Category 9: Entity relationships ---
    {
        "id": "cur-neg-role-1",
        "category": "9_entity_relationship",
        "is_consistent": False,
        "prev_context": "",
        "source": "דני תקף את יוסי במהלך הדיון.",
        "candidate": "יוסי תקף את דני במהלך הדיון.",
        "level": "b1",
    },
    {
        "id": "cur-neg-role-2",
        "category": "9_entity_relationship",
        "is_consistent": False,
        "prev_context": "",
        "source": "הבלוג ציטט מכתב ששלח לבק מורט קליין.",
        "candidate": "הבלוג כתב על מכתב שלבק שלח למורט קליין.",
        "level": "a2",
    },
    # --- Category 10: Information omission ---
    {
        "id": "cur-neg-omit-1",
        "category": "10_omission",
        "is_consistent": False,
        "prev_context": "",
        "source": "בית המשפט אישר את הבקשה, אך אסר לפרסם את שמות העדים.",
        "candidate": "בית המשפט אישר את הבקשה במלואה.",
        "level": "b1",
    },
]

# Controlled perturbation transforms applied to real dev/test positives.
PERTURBATIONS: list[tuple[str, str, str, str]] = [
    ("2_negation", r"\bלא\s+", "", "remove 'לא'"),
    ("2_negation", r"\bאינו\s+", "הוא ", "replace 'אינו' with 'הוא'"),
    ("4_quantification", r"\bחלק\s+", "כל ", "replace 'חלק' with 'כל'"),
    ("4_quantification", r"\bכמה\s+", "כל ה", "replace 'כמה' with 'כל ה'"),
    ("6_conditionality", r"\bאם\s+", "", "strip 'אם'"),
    ("7_temporal", r"\bלפני\b", "אחרי", "flip 'לפני' -> 'אחרי'"),
    ("7_temporal", r"\bאחרי\b", "לפני", "flip 'אחרי' -> 'לפני'"),
    ("8_comparison", r"\bיותר\b", "פחות", "flip 'יותר' -> 'פחות'"),
    ("8_comparison", r"\bפחות\b", "יותר", "flip 'פחות' -> 'יותר'"),
    ("3_modality", r"\bעלול\b", "חייב", "escalate 'עלול' -> 'חייב'"),
    ("3_modality", r"\bעשוי\b", "חייב", "escalate 'עשוי' -> 'חייב'"),
    ("1_attribution", r"לטענת\s+[^,]+,\s*", "", "strip 'לטענת X,'"),
    ("1_attribution", r"לדברי\s+[^,]+,\s*", "", "strip 'לדברי X,'"),
    ("1_attribution", r"לפי\s+[^,]+,\s*", "", "strip 'לפי X,'"),
]


def build_benchmark(dev_rows: list[dict], max_positives: int = 40) -> list[dict]:
    """Assemble benchmark combining curated minimal pairs + perturbed real outputs."""
    cases: list[dict] = list(CURATED_CASES)
    seen_pos = 0
    for row in dev_rows:
        out = str(row.get("output", "")).strip()
        src = str(row.get("source", "")).strip()
        if not src or not out or count_words(src) < 6:
            continue
        if seen_pos < max_positives:
            cases.append(
                {
                    "id": f"dev-pos-{row['id']}-{row.get('level', 'b1')}",
                    "category": "valid_real_distilled",
                    "is_consistent": True,
                    "prev_context": str(row.get("prev_context", "")),
                    "source": src,
                    "candidate": out,
                    "level": str(row.get("level", "b1")),
                }
            )
            seen_pos += 1
        for idx, (cat, pat, rep, desc) in enumerate(PERTURBATIONS):
            perturbed = re.sub(pat, rep, out, count=1)
            perturbed = re.sub(r"\s+", " ", perturbed).strip()
            if perturbed != out and len(perturbed) > 10:
                cases.append(
                    {
                        "id": f"dev-pert-{row['id']}-{idx}",
                        "category": cat,
                        "is_consistent": False,
                        "prev_context": str(row.get("prev_context", "")),
                        "source": src,
                        "candidate": perturbed,
                        "level": str(row.get("level", "b1")),
                        "perturbation": desc,
                    }
                )
    return cases


DEFAULT_THRESHOLDS = NLIThresholds()


def compute_roc_auc(y_true_corrupt: list[int], scores_corrupt: list[float]) -> float:
    """Compute exact AUROC where 1 = corrupted and higher score = corrupt."""
    pairs = sorted(zip(scores_corrupt, y_true_corrupt, strict=True), reverse=True)
    pos_total = sum(y_true_corrupt)
    neg_total = len(y_true_corrupt) - pos_total
    if pos_total == 0 or neg_total == 0:
        return 0.0
    tp = fp = 0
    prev_score = None
    points: list[tuple[float, float]] = [(0.0, 0.0)]
    for score, label in pairs:
        if prev_score is not None and score != prev_score:
            points.append((fp / neg_total, tp / pos_total))
        if label == 1:
            tp += 1
        else:
            fp += 1
        prev_score = score
    points.append((fp / neg_total, tp / pos_total))
    auc = 0.0
    for (x0, y0), (x1, y1) in zip(points, points[1:], strict=False):
        auc += (x1 - x0) * (y0 + y1) / 2.0
    return auc


@dataclass
class EvalMetrics:
    name: str
    total: int
    precision: float
    recall: float
    f1: float
    frr: float
    roc_auc: float
    ms_per_pair: float
    cat_recall: dict[str, float]


def evaluate_mode(
    name: str,
    cases: list[dict],
    analyzed_map: dict[str, AnalyzedSentence],
    sims: list[float],
    profiles: dict[str, ValidationProfile],
    nli_function=None,
    run_nli: str = "never",
    enforce_factuality: bool = True,
    thresholds: NLIThresholds = DEFAULT_THRESHOLDS,
) -> EvalMetrics:
    tp = fp = tn = fn = 0
    cat_hits: Counter[str] = Counter()
    cat_totals: Counter[str] = Counter()
    y_true: list[int] = []
    risk_scores: list[float] = []

    t0 = time.perf_counter()
    for case, sim in zip(cases, sims, strict=True):
        prof_base = profiles.get(case["level"], profiles["b1"])
        prof = ValidationProfile(
            **{
                **prof_base.__dict__,
                "check_offlist": False,
                "max_words": 80,
                "max_sentences": 8,
                "max_length_ratio": 3.0,
                "min_length_ratio": 0.0,
                "min_similarity": 0.75,
                "forbid_new_pronouns": False,
                "min_noun_retention": 0.0,
                "forbid_tense_shift": True,
                "enforce_factuality": enforce_factuality,
                "nli_thresholds": thresholds,
            }
        )
        src_a = analyzed_map[case["source"]]
        out_a = analyzed_map[case["candidate"]]
        pred_corrupt = False

        if name == "nli_only" and nli_function is not None:
            premise = (
                f"{case['prev_context'].strip()} {case['source']}".strip()
                if case.get("prev_context")
                else case["source"]
            )
            fail = check_nli_forward(
                premise, case["candidate"], nli_function, thresholds=thresholds
            )
            pred_corrupt = fail is not None
        else:
            verdict = check_pair(
                src_a,
                out_a,
                sim,
                profile=prof,
                prev_context=case.get("prev_context", ""),
                nli_function=nli_function,
                run_nli=run_nli,
            )
            pred_corrupt = not verdict.passed

        true_corrupt = not bool(case["is_consistent"])
        y_true.append(1 if true_corrupt else 0)
        risk_scores.append(1.0 if pred_corrupt else (1.0 - sim))
        if true_corrupt:
            cat = case["category"]
            cat_totals[cat] += 1
            if pred_corrupt:
                cat_hits[cat] += 1
        if true_corrupt and pred_corrupt:
            tp += 1
        elif not true_corrupt and pred_corrupt:
            fp += 1
        elif true_corrupt and not pred_corrupt:
            fn += 1
        else:
            tn += 1

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = (
        (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    )
    frr = fp / max(fp + tn, 1)
    cat_recall = {
        cat: cat_hits[cat] / count for cat, count in sorted(cat_totals.items())
    }
    return EvalMetrics(
        name=name,
        total=len(cases),
        precision=precision,
        recall=recall,
        f1=f1,
        frr=frr,
        roc_auc=compute_roc_auc(y_true, risk_scores),
        ms_per_pair=elapsed_ms / max(len(cases), 1),
        cat_recall=cat_recall,
    )


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK_PATH)
    parser.add_argument(
        "--dev-pairs", type=Path, default=DATA_DIR / "news_pairs_dev.jsonl"
    )
    parser.add_argument(
        "--nli-models",
        nargs="*",
        default=[],
        help="Optional HF NLI model IDs to benchmark alongside Tier 0",
    )
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    dev_rows = read_jsonl(args.dev_pairs) if args.dev_pairs.exists() else []
    if not dev_rows and (FIXTURES_DIR / "smoke_sentences.txt").exists():
        dev_rows = []
    cases = build_benchmark(dev_rows)
    if args.force or not args.benchmark.exists():
        write_jsonl_atomic(args.benchmark, cases, force=True)
    else:
        cases = read_jsonl(args.benchmark)

    if args.build_only:
        print(f"Built benchmark at {args.benchmark} with {len(cases)} cases.")
        return

    unique_texts = list({c["source"] for c in cases} | {c["candidate"] for c in cases})
    analyzed_list = analyze(unique_texts, show_progress=False)
    analyzed_map = dict(zip(unique_texts, analyzed_list, strict=True))
    sims = labse_similarities(
        [c["source"] for c in cases], [c["candidate"] for c in cases]
    )
    profiles = {lv: profile_by_name(lv) for lv in ("a1", "a2", "b1", "b2", "c1")}

    runs = [
        evaluate_mode(
            "baseline_labse",
            cases,
            analyzed_map,
            sims,
            profiles,
            nli_function=None,
            run_nli="never",
            enforce_factuality=False,
        ),
        evaluate_mode(
            "tier0_structural",
            cases,
            analyzed_map,
            sims,
            profiles,
            nli_function=None,
            run_nli="never",
            enforce_factuality=True,
        ),
    ]
    for model_id in args.nli_models or [DEFAULT_NLI_MODEL]:
        try:
            verifier = get_nli_verifier(model_id)
        except Exception as err:
            print(f"Skipping NLI model {model_id}: {err}")
            continue
        short = model_id.split("/")[-1]
        runs.append(
            evaluate_mode(
                f"nli_only ({short})",
                cases,
                analyzed_map,
                sims,
                profiles,
                nli_function=verifier.score_pairs,
                run_nli="always",
                enforce_factuality=False,
            )
        )
        runs.append(
            evaluate_mode(
                f"tier0+nli_on_alert ({short})",
                cases,
                analyzed_map,
                sims,
                profiles,
                nli_function=verifier.score_pairs,
                run_nli="on_alert",
                enforce_factuality=True,
            )
        )
        runs.append(
            evaluate_mode(
                f"tier0+nli_always ({short})",
                cases,
                analyzed_map,
                sims,
                profiles,
                nli_function=verifier.score_pairs,
                run_nli="always",
                enforce_factuality=True,
            )
        )

    lines = [
        "# Factuality Verifier Evaluation (`HebSimpFact`)",
        "",
        f"- Benchmark: `{args.benchmark}` ({len(cases)} pairs: "
        f"{sum(1 for c in cases if c['is_consistent'])} consistent, "
        f"{sum(1 for c in cases if not c['is_consistent'])} corrupted)",
        "",
        "| Mode | Precision | Recall | F1 | FRR (lower=better) | ROC-AUC | ms/pair |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in runs:
        lines.append(
            f"| {r.name} | {r.precision:.3f} | {r.recall:.3f} | {r.f1:.3f} | "
            f"{r.frr:.3f} | {r.roc_auc:.3f} | {r.ms_per_pair:.1f} |"
        )
    all_cats = sorted({c for r in runs for c in r.cat_recall})
    if all_cats:
        lines.extend(["", "## Per-Category Corruption Recall", ""])
        lines.append("| Category | " + " | ".join(r.name for r in runs) + " |")
        lines.append("|---|" + "|".join("---:" for _ in runs) + "|")
        for cat in all_cats:
            vals = " | ".join(f"{r.cat_recall.get(cat, 0.0):.2f}" for r in runs)
            lines.append(f"| {cat} | {vals} |")

    print("\n".join(lines))
    write_report("factuality_eval.md", lines)


if __name__ == "__main__":
    main()
