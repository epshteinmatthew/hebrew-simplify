"""Fast unit tests for Track 2 news pipeline and LlamaCppGenerator."""

from pathlib import Path

import pytest

from hebsimp.local_llm_generator import LlamaCppGenerator
from hebsimp.news_pipeline import (
    NewsArticle,
    build_teacher_user_message,
    collect_news_sources,
    format_student_sft_messages,
    news_training_filter_profile,
)


def test_collect_news_sources_tracks_prev_context_and_mixes_wiki(
    tmp_path: Path,
) -> None:
    articles = [
        NewsArticle(
            article_id="art-1",
            title="Title",
            text=(
                "הממשלה החליטה לאשר את התקציב החדש לשנת 2027 ברוב גדול בכנסת.\n"
                "ראש האופוזיציה ביקר את ההחלטה בחריפות וטען כי היא תפגע בציבור."
            ),
            origin="local",
        )
    ]
    wiki_path = tmp_path / "wiki.jsonl"
    wiki_path.write_text(
        '{"id":"he-1","article_id":"w1","article_title":"W","text":"'
        + " ".join(["מילה"] * 10)
        + '","n_words":10,"split":"train"}\n',
        encoding="utf-8",
    )
    records, counts = collect_news_sources(
        articles, wiki_path, news_limit=5, wiki_limit=1
    )
    assert counts["news_kept"] == 2
    assert counts["wiki_kept"] == 1
    news_rows = sorted(
        [r for r in records if r["domain"] == "news"],
        key=lambda r: len(r["prev_context"]),
    )
    assert news_rows[0]["prev_context"] == ""
    assert news_rows[1]["prev_context"] == news_rows[0]["source"]


def test_teacher_prompt_and_sft_messages() -> None:
    msg = build_teacher_user_message(
        "משפט מקורי.", prev_context="משפט קודם.", level="beginner"
    )
    assert "<level>beginner</level>" in msg
    assert "<sentence>משפט מקורי.</sentence>" in msg
    assert "<context>" not in msg

    pron_msg = build_teacher_user_message(
        "הוא הציע חוק חדש.", prev_context="שר המשפטים דיבר בכנסת.", level="a2"
    )
    assert "<level>a2</level>" in pron_msg
    assert "<context>שר המשפטים דיבר בכנסת.</context>" in pron_msg

    sft = format_student_sft_messages("מקור", "פשוט", level="intermediate")
    assert [m["role"] for m in sft] == ["system", "user", "assistant"]
    assert "<level>intermediate</level>" in sft[1]["content"]
    assert sft[2]["content"] == "פשוט"


def test_a1_c1_profiles_and_model_meta_routing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    from hebsimp.local_llm_generator import RemoteLLMGenerator, resolve_gpu_layers
    from hebsimp.news_pipeline import training_filter_profiles
    from hebsimp.validator import profile_by_name, profiles_for_level

    cascade = [p.name for p in profiles_for_level("a2")]
    assert cascade == ["a2", "b1", "b2", "c1"]
    assert profile_by_name("n1").name == "c1"
    assert profile_by_name("a1").max_words < profile_by_name("a2").max_words
    assert training_filter_profiles()["a2"].min_noun_retention == 0.0
    assert training_filter_profiles()["a1"].check_offlist is True
    assert training_filter_profiles()["a1"].allow_kept_source_lemmas is True

    from hebsimp.news_pipeline import balance_multitask_rows

    skewed = [{"task": "word", "level": "a2", "i": i} for i in range(10)] + [
        {"task": "unpack", "level": "a1", "i": i} for i in range(2)
    ]
    bal = balance_multitask_rows(skewed, max_per_bucket=5, min_per_bucket=4)
    from collections import Counter

    counts = Counter((r["task"], r["level"]) for r in bal)
    assert counts[("word", "a2")] == 5
    assert counts[("unpack", "a1")] == 4

    # When model_meta.json lists A1-B2, LlamaCppGenerator uses those level tags;
    # otherwise it safely falls back to intermediate.
    gen_legacy = LlamaCppGenerator(
        llm=None,
        hard_words_function=lambda _s: [],
        system_prompt="sys",
    )
    assert gen_legacy.resolve_prompt_level("a2") == "intermediate"

    gen_multi = LlamaCppGenerator(
        llm=None,
        hard_words_function=lambda _s: [],
        system_prompt="sys",
        supported_levels=frozenset({"a1", "a2", "b1", "b2"}),
    )
    assert gen_multi.resolve_prompt_level("a2") == "a2"
    assert gen_multi.resolve_prompt_level("c1") == "b2"
    assert gen_multi.resolve_prompt_level("n1") == "b2"

    remote = RemoteLLMGenerator(
        base_url="http://127.0.0.1:8081/v1",
        model="hebsimp-student",
        hard_words_function=lambda _s: [],
    )
    assert remote.resolve_prompt_level("c1") == "b2"
    monkeypatch.setenv("HEBSIMP_GPU_LAYERS", "16")
    assert resolve_gpu_layers(None) == 16
    assert resolve_gpu_layers(0) == 0

    meta_file = tmp_path / "model_meta.json"
    meta_file.write_text(
        json.dumps({"levels": ["a1", "a2", "b1", "b2"]}), encoding="utf-8"
    )
    assert json.loads(meta_file.read_text(encoding="utf-8"))["levels"] == [
        "a1",
        "a2",
        "b1",
        "b2",
    ]


def test_news_training_filter_has_no_offlist_loophole() -> None:
    profile = news_training_filter_profile(whitelist=frozenset({"א", "ב"}))
    assert profile.max_kept_source_nouns == 0
    assert profile.forbid_new_pronouns is True
    assert profile.min_length_ratio >= 0.70
    assert profile.min_noun_retention >= 0.70


def test_llama_cpp_generator_cleans_reply_and_tries_hints() -> None:
    class FakeLlama:
        def __init__(self) -> None:
            self.calls = 0
            self.temps: list[float] = []
            self.prompts: list[str] = []

        def create_chat_completion(self, messages, temperature, max_tokens):
            self.calls += 1
            self.temps.append(temperature)
            self.prompts.append(messages[1]["content"])
            return {
                "choices": [
                    {"message": {"content": f'"<simple>תשובה {self.calls}.</simple>"'}}
                ]
            }

    fake = FakeLlama()
    gen = LlamaCppGenerator(
        llm=fake,
        hard_words_function=lambda _s: ["קשה"],
        system_prompt="sys",
    )
    candidates = gen.generate_candidates("משפט קשה.")
    assert candidates == ["תשובה 1.", "תשובה 2."]
    assert fake.temps == [0.0, 0.35]
    assert "<level>intermediate</level>" in fake.prompts[0]
    assert "<sentence>משפט קשה.</sentence>" in fake.prompts[0]


def test_allow_kept_source_lemmas_permits_source_but_blocks_new_offlist() -> None:
    from hebsimp.records import AnalyzedSentence, Token
    from hebsimp.validator import FailureReason, check_lemmas_on_list

    src = AnalyzedSentence(
        "אישום חריג.",
        [
            Token("אישום", "אישום", "NOUN", False, {}),
            Token("חריג", "חריג", "ADJ", False, {}),
        ],
    )
    kept_out = AnalyzedSentence(
        "אישום שונה.",
        [
            Token("אישום", "אישום", "NOUN", False, {}),
            Token("שונה", "שונה", "ADJ", False, {}),
        ],
    )
    new_out = AnalyzedSentence(
        "אישום מוזר.",
        [
            Token("אישום", "אישום", "NOUN", False, {}),
            Token("מוזר", "מוזר", "ADJ", False, {}),
        ],
    )
    wl = frozenset({"שונה"})
    assert (
        check_lemmas_on_list(src, kept_out, wl, allow_kept_source_lemmas=True) is None
    )
    fail = check_lemmas_on_list(src, new_out, wl, allow_kept_source_lemmas=True)
    assert fail is not None and fail.reason == FailureReason.OFF_LIST_LEMMA
