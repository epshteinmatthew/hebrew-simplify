"""Fast unit tests for spoken+news+wiki blended vocabulary ranking."""

from __future__ import annotations

from hebsimp.records import AnalyzedSentence, Token
from hebsimp.whitelist import build_blended_lemma_scores, ranked_lemmas


def test_blended_lemma_scores_promotes_everyday_and_drops_stray_pronouns() -> None:
    wiki = [
        AnalyzedSentence(
            "ראפר גר בקתדרלה בפלך.",
            [
                Token("ראפר", "ראפר", "NOUN", False, {}),
                Token("קתדרלה", "קתדרלה", "NOUN", False, {}),
                Token("פלך", "פלך", "NOUN", False, {}),
                Token("שלח", "שלח", "VERB", False, {}),
            ],
        )
    ] * 4
    news = [
        AnalyzedSentence(
            "הוא שלח בקשה לממשלה.",
            [
                Token("הוא", "הוא", "PRON", False, {}),
                Token("שלח", "שלח", "VERB", False, {}),
                Token("בקשה", "בקשה", "NOUN", False, {}),
                Token("לממשלה", "ממשלה", "NOUN", False, {}),
            ],
        ),
        AnalyzedSentence(
            "הוא שלח בקשה.",
            [
                Token("הוא", "הוא", "PRON", False, {}),
                Token("שלח", "שלח", "VERB", False, {}),
                Token("בקשה", "בקשה", "NOUN", False, {}),
            ],
        ),
        # Single mis-tag of pronoun הוא as VERB should not leak it into content lemmas.
        AnalyzedSentence("הוא בא.", [Token("הוא", "הוא", "VERB", False, {})]),
    ]
    subtitles = [("שלח", 50_000), ("בקשה", 40_000), ("הוא", 1_500_000)]

    blended = build_blended_lemma_scores(wiki, news, [], subtitles)
    order = [lem for lem, _ in ranked_lemmas(blended)]
    assert "הוא" not in blended
    assert order.index("שלח") < order.index("קתדרלה")
    assert order.index("בקשה") < order.index("פלך")
