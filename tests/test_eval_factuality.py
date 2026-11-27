"""Fast tests for scripts/eval_factuality.py benchmark builder and metrics."""

import importlib.util
import sys
from pathlib import Path

from hebsimp.records import AnalyzedSentence, Token


def _load_eval_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "eval_factuality.py"
    spec = importlib.util.spec_from_file_location("eval_factuality", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_build_benchmark_creates_all_10_corruption_categories() -> None:
    mod = _load_eval_module()
    cases = mod.build_benchmark(
        [
            {
                "id": "news-1",
                "level": "a2",
                "source": "לדברי השר, הממשלה לא תבטל את החוק אם ההצעה תעבור.",
                "output": (
                    "לדברי השר, הממשלה לא תבטל את החוק אם ההצעה תעבור, "
                    "חלק מחברי הכנסת תומכים יותר מפעם."
                ),
            }
        ]
    )
    cats = {c["category"] for c in cases}
    for prefix in ("1_", "2_", "3_", "4_", "5_", "6_", "7_", "8_", "9_", "10_"):
        assert any(c.startswith(prefix) for c in cats), f"Missing category {prefix}"
    assert any(c["is_consistent"] for c in cases)
    assert any(c["id"].startswith("dev-pert-") for c in cases)


def test_compute_roc_auc_and_evaluate_mode() -> None:
    mod = _load_eval_module()
    assert mod.compute_roc_auc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) == 1.0
    assert mod.compute_roc_auc([1, 0], [0.1, 0.9]) == 0.0

    src = "הממשלה לא תבטל את החוק."
    bad = "הממשלה תבטל את החוק."
    good = "הממשלה לא תסיר את החוק."
    analyzed_map = {
        src: AnalyzedSentence(
            src,
            [
                Token("הממשלה", "ממשלה", "NOUN", False, {}),
                Token("לא", "לא", "ADV", False, {}),
                Token("תבטל", "ביטל", "VERB", False, {"Tense": "Fut"}),
            ],
        ),
        bad: AnalyzedSentence(
            bad,
            [
                Token("הממשלה", "ממשלה", "NOUN", False, {}),
                Token("תבטל", "ביטל", "VERB", False, {"Tense": "Fut"}),
            ],
        ),
        good: AnalyzedSentence(
            good,
            [
                Token("הממשלה", "ממשלה", "NOUN", False, {}),
                Token("לא", "לא", "ADV", False, {}),
                Token("תסיר", "הסיר", "VERB", False, {"Tense": "Fut"}),
            ],
        ),
    }
    cases = [
        {
            "id": "1",
            "category": "2_negation",
            "is_consistent": False,
            "prev_context": "",
            "source": src,
            "candidate": bad,
            "level": "b1",
        },
        {
            "id": "2",
            "category": "valid",
            "is_consistent": True,
            "prev_context": "",
            "source": src,
            "candidate": good,
            "level": "b1",
        },
    ]
    from hebsimp.validator import profile_by_name

    m = mod.evaluate_mode(
        "tier0_structural",
        cases,
        analyzed_map,
        [0.92, 0.90],
        {"b1": profile_by_name("b1")},
        enforce_factuality=True,
    )
    assert m.recall == 1.0
    assert m.frr == 0.0


def test_build_nli_training_rows_splits_without_leakage() -> None:
    path = (
        Path(__file__).resolve().parents[1] / "scripts" / "train_factuality_verifier.py"
    )
    spec = importlib.util.spec_from_file_location("train_factuality_verifier", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    rows = [
        {
            "id": "n-1",
            "article_id": "art-1",
            "source": "הממשלה לא תבטל את החוק.",
            "output": "הממשלה לא תוריד את החוק.",
            "prev_context": "אתמול נערכה הצבעה.",
        },
        {
            "id": "n-2",
            "article_id": "art-2",
            "source": "לפני הישיבה אמר השר אם ההצעה תעבור, זה יקרה.",
            "output": "השר אמר אם ההצעה תעבור, זה יקרה לפני הישיבה.",
            "prev_context": "",
        },
    ]
    tr, dv = mod.build_nli_training_rows(
        rows, entail_idx=0, neutral_idx=2, contradict_idx=1
    )
    combined = tr + dv
    assert any(
        r["label"] == 0 and "אתמול נערכה הצבעה." in r["premise"] for r in combined
    )
    assert any(r["label"] in (1, 2) for r in combined)
