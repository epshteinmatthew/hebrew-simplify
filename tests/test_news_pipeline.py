"""Fast unit tests for Track 2 news pipeline and LlamaCppGenerator."""

from pathlib import Path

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

    sft = format_student_sft_messages("מקור", "פשוט", level="intermediate")
    assert [m["role"] for m in sft] == ["system", "user", "assistant"]
    assert "<level>intermediate</level>" in sft[1]["content"]
    assert sft[2]["content"] == "פשוט"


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
