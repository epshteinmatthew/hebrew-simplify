"""Fast unit tests for Track 3 C1 + A1-C1 circumlocution pipeline & runtime."""

from __future__ import annotations

import json
from pathlib import Path

from hebsimp.circ_pipeline import (
    build_circ_unpack_teacher_message,
    build_circ_word_teacher_message,
    check_word_circumlocution,
    extract_wiktionary_senses,
    parse_circ_unpack_json,
    parse_circ_word_json,
    pick_c1_sources,
    pick_unpack_sources,
    pick_word_targets,
    splice_word_replacement,
    strip_wikitext,
    word_levels_for_rank,
)
from hebsimp.circumlocution import StudentCircumlocutionModel
from hebsimp.local_llm_generator import LlamaCppGenerator, read_model_meta
from hebsimp.news_pipeline import format_multitask_sft_messages
from hebsimp.records import AnalyzedSentence, Token
from hebsimp.validator import circumlocution_profile


def test_wiktionary_strip_and_extract_senses() -> None:
    wikitext = """
==מְצוּקָה==
{{ניתוח דקדוקי|חלק דיבר=שם־עצם}}
# {{רובד|לשון המקרא}} מצב קשה הנגרם עקב כאב פיזי או [[מועקה]] נפשית.
#:* דוגמה שאין לכלול אותה.
# א) [[מחסור]] חמור ו[[צרה]].
===גיזרון===
* מקור כלשהו.
"""
    senses, redirect = extract_wiktionary_senses(wikitext)
    assert redirect is None
    assert len(senses) == 2
    assert senses[0] == "מצב קשה הנגרם עקב כאב פיזי או מועקה נפשית"
    assert senses[1] == "מחסור חמור וצרה"
    assert strip_wikitext("<!-- note --> [[קישור|מילה פשוטה]].") == "מילה פשוטה"

    red_senses, target = extract_wiktionary_senses("#הפניה [[עלה#עִלָּה]]")
    assert red_senses == []
    assert target == "עלה"


def test_source_collectors_and_word_levels() -> None:
    assert word_levels_for_rank(1_200) == ["a1", "a2"]
    assert word_levels_for_rank(3_200) == ["a1", "a2", "b1"]
    assert word_levels_for_rank(9_000) == ["a1", "a2", "b1", "b2", "c1"]

    long_sent = " ".join(["מילה"] * 22) + "."
    short_sent = "המשפט קצר מאוד."
    rows = [
        {
            "id": "n-1",
            "article_id": "a1",
            "split": "train",
            "domain": "news",
            "source": long_sent,
            "prev_context": "הממשלה דיברה.",
        },
        {
            "id": "n-2",
            "article_id": "a2",
            "split": "dev",
            "domain": "news",
            "source": short_sent,
            "prev_context": "",
        },
    ]
    analyzed = {
        long_sent: AnalyzedSentence(
            long_sent,
            [Token("המצוקה", "מצוקה", "NOUN", False, {})]
            + [Token("טוב", "טוב", "ADJ", False, {})] * 21,
        ),
        short_sent: AnalyzedSentence(
            short_sent,
            [Token("קצר", "קצר", "ADJ", False, {})],
        ),
    }
    ranks = {"טוב": 50, "קצר": 200, "מצוקה": 8_500}
    wikt = {"מצוקה": ["מצב קשה מאוד"]}

    assert [r["id"] for r in pick_c1_sources(rows, analyzed, ranks)] == ["n-1"]
    unpack = pick_unpack_sources(rows, analyzed, ranks)
    assert len(unpack) == 1 and "מצוקה" in unpack[0]["hard_words"]

    words = pick_word_targets(rows, analyzed, ranks, wikt)
    assert len(words) == 1
    assert words[0]["target"] == "המצוקה"
    assert words[0]["wiktionary"] == ["מצב קשה מאוד"]
    assert words[0]["levels"] == ["a1", "a2", "b1", "b2", "c1"]


def test_teacher_prompts_and_json_parsers() -> None:
    word_msg = build_circ_word_teacher_message(
        {
            "sentence": "החברה נמצאת במצוקה.",
            "target": "במצוקה",
            "lemma": "מצוקה",
            "wiktionary": ["מצב קשה"],
            "levels": ["a1", "a2"],
        }
    )
    assert "<wiktionary>מצב קשה</wiktionary>" in word_msg
    assert "<levels>a1, a2</levels>" in word_msg

    unpack_msg = build_circ_unpack_teacher_message(
        {
            "source": "הוא טען כי הדוח חמור.",
            "prev_context": "השר דיבר.",
            "hard_words": ["חמור"],
            "levels": ["a1", "b1"],
        }
    )
    assert "<context>השר דיבר.</context>" in unpack_msg

    raw_word = (
        "<think>ok</think>```json\n"
        '{"a1":{"replace":"בקושי גדול","gloss":"מצב קשה מאוד"}}\n```'
    )
    parsed_word = parse_circ_word_json(raw_word, ["a1", "a2"])
    assert parsed_word == {"a1": ("בקושי גדול", "מצב קשה מאוד")}

    parsed_unpack = parse_circ_unpack_json('{"a1":"פשוט.","c1":"מדויק."}', ["a1", "c1"])
    assert parsed_unpack == {"a1": "פשוט.", "c1": "מדויק."}


def test_word_validation_catches_echo_drift_and_hard_gloss() -> None:
    spliced = splice_word_replacement("החברה נמצאה במצוקה קשה.", "במצוקה", "בקושי רב")
    assert spliced == "החברה נמצאה בקושי רב קשה."

    easy_gloss = AnalyzedSentence(
        "מצב קשה מאוד",
        [Token("מצב", "מצב", "NOUN", False, {}), Token("קשה", "קשה", "ADJ", False, {})],
    )
    ranks = {"מצב": 100, "קשה": 200, "מועקה": 9_500}
    assert (
        check_word_circumlocution(
            "במצוקה", 8_500, "a1", "במצב קשה", "מצב קשה מאוד", 0.85, easy_gloss, ranks
        )
        == []
    )

    bad = check_word_circumlocution(
        "התחייבנו",
        5_000,
        "a1",
        "חייבים",
        "זה אומר חיוב",
        0.50,
        AnalyzedSentence("מועקה", [Token("מועקה", "מועקה", "NOUN", False, {})]),
        ranks,
        target_lemma="התחייב",
    )
    assert "META_PREFIX" in bad
    assert "ROOT_ECHO" in bad
    assert "MEANING_DRIFT" in bad
    assert "GLOSS_TOO_HARD" in bad


def test_multitask_sft_student_circumlocution_and_profiles(tmp_path: Path) -> None:
    sft_word = format_multitask_sft_messages(
        {
            "task": "word",
            "level": "b2",
            "sentence": "נדרשת אכיפה חזקה.",
            "target": "אכיפה",
            "replace": "שמירה על החוק",
            "gloss": "בדיקה שהחוק מתקיים",
        }
    )
    assert "<task>word</task>" in sft_word[1]["content"]
    assert "<level>b2</level>" in sft_word[1]["content"]
    assert sft_word[2]["content"] == "החלפה: שמירה על החוק\nהסבר: בדיקה שהחוק מתקיים"

    sft_unpack = format_multitask_sft_messages(
        {
            "task": "unpack",
            "level": "a2",
            "source": "הוא המשיך.",
            "prev_context": "השר דיבר.",
            "output": "השר המשיך.",
        }
    )
    assert "<task>unpack</task>" in sft_unpack[1]["content"]
    assert "<context>השר דיבר.</context>" in sft_unpack[1]["content"]

    meta_path = tmp_path / "model_meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "levels": ["a1", "a2", "b1", "b2", "c1"],
                "tasks": ["simplify", "unpack", "word"],
            }
        ),
        encoding="utf-8",
    )
    levels, tasks = read_model_meta(meta_path)
    assert "c1" in levels
    assert {"simplify", "unpack", "word"} == tasks

    prompts: list[str] = []

    class FakeStudentGen(LlamaCppGenerator):
        def complete(
            self, user_message: str, temperature: float = 0.0, max_tokens: int = 400
        ) -> str:
            prompts.append(user_message)
            if "<task>word</task>" in user_message:
                return "החלפה: שמירה על החוק\nהסבר: בדיקה שהחוק מתקיים"
            return "משפט מפורק."

    gen = FakeStudentGen(
        llm=None,
        hard_words_function=lambda _s: [],
        system_prompt="sys",
        supported_levels=levels,
        supported_tasks=tasks,
    )
    assert gen.resolve_prompt_level("c1") == "c1"

    circ = StudentCircumlocutionModel(gen)
    wres = circ.circumlocute_word("אכיפה", context="נדרשת אכיפה חזקה.", level="c1")
    assert wres.replacement == "שמירה על החוק"
    assert "<task>word</task>" in prompts[0]
    assert "<level>c1</level>" in prompts[0]

    assert circ.circumlocute_sentence("משפט דחוס.", level="b2") == "משפט מפורק."
    assert "<task>unpack</task>" in prompts[1]
    assert "<level>b2</level>" in prompts[1]

    p_a1 = circumlocution_profile(level="a1")
    p_c1 = circumlocution_profile(level="c1")
    assert p_a1.max_length_ratio > p_c1.max_length_ratio
    assert p_a1.min_similarity < p_c1.min_similarity
