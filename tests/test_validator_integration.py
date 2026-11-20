"""Integration tests: hand-made pairs through the real analyzer and LaBSE.

Slow (loads both models) and needs data/whitelist.txt from Step 1, so they
are marked `slow` and skipped when the whitelist is missing. Run with:
    uv run pytest -m slow
Expected results live in tests/fixtures/validator_cases.jsonl and are
Matthew's to correct; cases marked "unsure" depend on the whitelist.
"""

import json

import pytest

from hebsimp.config import FIXTURES_DIR
from hebsimp.whitelist import WHITELIST_PATH

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        not WHITELIST_PATH.exists(),
        reason="data/whitelist.txt not found. Run scripts/01_build_whitelist.py.",
    ),
]


def load_cases() -> list[dict]:
    path = FIXTURES_DIR / "validator_cases.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


CASES = load_cases()


@pytest.fixture(scope="module")
def results() -> dict:
    from hebsimp.validator import validate_many

    pairs = []
    for case in CASES:
        pairs.append((case["source"], case["output"]))
    by_id = {}
    for case, result in zip(CASES, validate_many(pairs), strict=True):
        by_id[case["id"]] = result
    return by_id


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_case(case: dict, results: dict) -> None:
    result = results[case["id"]]
    reasons = sorted(failure.reason.value for failure in result.failures)
    details = [
        f"{failure.reason.value}: {failure.detail}" for failure in result.failures
    ]
    message = f"similarity {result.similarity:.3f}; failures {details}"
    assert result.passed == case["expected_passed"], message
    assert reasons == sorted(case["expected_reasons"]), message
