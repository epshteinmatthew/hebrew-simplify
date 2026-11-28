"""Fast unit tests for two-model server, caching, SSE, circumlocution, and extension."""

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

from hebsimp.circumlocution import CircumlocutionModel, parse_word_circumlocution
from hebsimp.generators import FakeGenerator
from hebsimp.records import AnalyzedSentence, Token, ValidationResult
from hebsimp.server import SimplifierService, create_server
from hebsimp.simplifier import LadderTools
from hebsimp.substitutor import SubstitutionResult

ROOT_DIR = Path(__file__).resolve().parents[1]


class FakeCircLlama:
    """Deterministic fake llama_cpp for testing CircumlocutionModel offline."""

    def __init__(self, replies: dict[str, str]) -> None:
        self.replies = replies
        self.calls = 0

    def create_chat_completion(self, messages, temperature, max_tokens):
        self.calls += 1
        prompt = messages[0]["content"]
        for needle, reply in self.replies.items():
            if needle in prompt:
                return {"choices": [{"message": {"content": reply}}]}
        return {"choices": [{"message": {"content": "הסבר פשוט"}}]}


def _make_service(
    tmp_path: Path | None = None, with_circ: bool = True
) -> tuple[SimplifierService, FakeCircLlama | None]:
    s1 = "הקונסטלציה של הצורה."
    s2 = "הצורה הפשוטה והטובה."
    s_unpacked = "הצורה שהוסברה במילים פשוטות."
    s_smoothed = "הצורה פשוטה. היא ברורה."
    wl = frozenset({"צורה", "פשוט", "טוב", "ברור", "הוסבר", "מילה", "של", "היא"})
    analyses = {
        s1: AnalyzedSentence(
            s1,
            [
                Token("הקונסטלציה", "קונסטלציה", "ADJ", False, {}),
                Token("הצורה", "צורה", "NOUN", False, {}),
            ],
        ),
        s2: AnalyzedSentence(
            s2,
            [
                Token("הצורה", "צורה", "NOUN", False, {}),
                Token("הפשוטה", "פשוט", "ADJ", False, {}),
                Token("והטובה", "טוב", "ADJ", False, {}),
            ],
        ),
        s_unpacked: AnalyzedSentence(
            s_unpacked,
            [
                Token("הצורה", "צורה", "NOUN", False, {}),
                Token("פשוטות", "פשוט", "ADJ", False, {}),
            ],
        ),
        s_smoothed: AnalyzedSentence(
            s_smoothed,
            [
                Token("הצורה", "צורה", "NOUN", False, {}),
                Token("פשוטה", "פשוט", "ADJ", False, {}),
            ],
        ),
    }
    tools = LadderTools(
        analyze_function=lambda texts: [
            analyses.get(t, AnalyzedSentence(t, [])) for t in texts
        ],
        validate_function=lambda pairs: [
            ValidationResult(True, [], 0.95) for _src, _out in pairs
        ],
        fallback_function=lambda sentence: SubstitutionResult(sentence.text, [], []),
        whitelist=wl,
        similarity_function=lambda srcs, outs: [0.95 for _ in srcs],
    )
    gen = FakeGenerator({s1: [s2], s_unpacked: [s_smoothed]})
    fake_circ_llm = None
    circ_model = None
    if with_circ:
        fake_circ_llm = FakeCircLlama(
            {
                "מטרה: התפרצויות": "החלפה: פריצות\nהסבר: כניסה בכוח למקום",
                s1: s_unpacked,
                s2: s_unpacked,
            }
        )
        circ_model = CircumlocutionModel(llm=fake_circ_llm)
    db_path = (tmp_path / "cache.sqlite") if tmp_path is not None else None
    svc = SimplifierService(
        generator=gen,
        tools=tools,
        circumlocution=circ_model,
        cache_path=db_path,
    )
    return svc, fake_circ_llm


def test_parse_word_circumlocution_handles_both_formats() -> None:
    rep, gloss = parse_word_circumlocution(
        "החלפה: כסף בכוח\nהסבר: תשלום באיומים", "פרוטקשן"
    )
    assert rep == "כסף בכוח"
    assert gloss == "תשלום באיומים"

    rep2, gloss2 = parse_word_circumlocution("הסבר קצר.", "מילה")
    assert rep2 == "הסבר קצר"
    assert gloss2 == "הסבר קצר"


def test_two_stage_circumlocution_word_mode_and_cache(tmp_path: Path) -> None:
    svc, fake_circ = _make_service(tmp_path=tmp_path)
    assert fake_circ is not None

    # Pass 1 at intermediate uses 1.7B grammar only (0 calls to 7B circumlocution).
    p1 = svc.simplify_texts(["הקונסטלציה של הצורה."], level="intermediate", pass_num=1)
    assert p1[0]["text"] == "הצורה הפשוטה והטובה."
    assert fake_circ.calls == 0

    # Cache hit on identical Pass 1 works with SQLite persistence.
    svc2, _ = _make_service(tmp_path=tmp_path, with_circ=False)
    cached = svc2.simplify_texts(
        ["הקונסטלציה של הצורה."], level="intermediate", pass_num=1
    )
    assert cached[0]["text"] == "הצורה הפשוטה והטובה."

    # Pass 2 triggers Stage 1 (7B) -> Stage 2 (1.7B smoothing).
    p2 = svc.simplify_texts([p1[0]["text"]], level="intermediate", pass_num=2)
    assert p2[0]["text"] == "הצורה פשוטה. היא ברורה."
    assert fake_circ.calls == 1

    # Single-word inline (default) vs parenthesis mode.
    w_inline = svc.simplify_word(
        "התפרצויות", context="אירעו התפרצויות באתר.", style="inline"
    )
    assert w_inline["text"] == "פריצות"

    w_paren = svc.simplify_word(
        "התפרצויות", context="אירעו התפרצויות באתר.", style="parenthesis"
    )
    assert w_paren["text"] == "התפרצויות (כניסה בכוח למקום)"


def test_http_server_routes_word_stream_and_validation() -> None:
    svc, _ = _make_service()
    httpd = create_server(svc, host="127.0.0.1", port=0)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/") as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "levelSelect" in html
            assert "styleSelect" in html
            assert "diffToggle" in html
            assert "diffLegend" in html
            assert "computeWordDiff" in html

        with urllib.request.urlopen(f"{base}/health") as resp:
            health = json.loads(resp.read().decode("utf-8"))
            assert health["status"] == "ok"
            assert health["circumlocution_available"] is True

        # Word mode endpoint
        word_req = urllib.request.Request(
            f"{base}/simplify",
            data=json.dumps(
                {
                    "mode": "word",
                    "word": "התפרצויות",
                    "context": "אירעו התפרצויות",
                    "style": "parenthesis",
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(word_req) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            assert body["text"] == "התפרצויות (כניסה בכוח למקום)"

        # SSE streaming endpoint
        stream_req = urllib.request.Request(
            f"{base}/simplify/stream",
            data=json.dumps(
                {"texts": ["הקונסטלציה המסובכת."], "level": "light", "pass": 1}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(stream_req) as resp:
            raw_sse = resp.read().decode("utf-8")
            assert '"index": 0' in raw_sse
            assert '"done": true' in raw_sse

        bad_req = urllib.request.Request(
            f"{base}/simplify",
            data=b"{not-json",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(bad_req)
            raise AssertionError("Expected HTTP 400")
        except urllib.error.HTTPError as err:
            assert err.code == 400
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_extension_manifest_and_settings_present() -> None:
    ext_dir = ROOT_DIR / "extension"
    manifest = json.loads((ext_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["manifest_version"] == 3
    assert manifest["background"]["service_worker"] == "background.js"
    assert manifest["background"]["scripts"] == ["background.js"]
    assert {"contextMenus", "storage", "activeTab", "scripting"}.issubset(
        set(manifest["permissions"])
    )
    assert manifest["browser_specific_settings"]["gecko"]["id"]

    popup_html = (ext_dir / "popup.html").read_text(encoding="utf-8")
    assert "levelSelect" in popup_html
    assert "wordStyleSelect" in popup_html
    assert "showChangesToggle" in popup_html
    assert "progressFill" in popup_html
    assert "Simplify page content" in popup_html
    content_js = (ext_dir / "content.js").read_text(encoding="utf-8")
    assert "SIMPLIFY_SELECTION" in content_js
    assert "PAGE_CHUNK" in content_js
    assert "SET_SHOW_CHANGES" in content_js
    assert "computeWordDiff" in content_js
    assert "hebsimp-progress" in content_js
    bg_js = (ext_dir / "background.js").read_text(encoding="utf-8")
    assert "PAGE_PROGRESS" in bg_js
    assert "GET_PAGE_STATUS" in bg_js


def test_pronoun_context_and_stage2_verb_guard() -> None:
    s1 = "הרב מרגולין דיבר."
    s2 = "הוא ביקש להרים יד."
    s2_unp = "הוא ביקש להרים את היד."
    s2_corrupt = "הוא ביקש לרמות את היד."
    wl = frozenset({"ביקש", "הרים", "יד"})
    analyses = {
        s1: AnalyzedSentence(
            s1,
            [
                Token("הרב", "רב", "NOUN", False, {}),
                Token("דיבר", "דיבר", "VERB", False, {}),
            ],
        ),
        s2: AnalyzedSentence(
            s2,
            [
                Token("הוא", "הוא", "PRON", False, {}),
                Token("ביקש", "ביקש", "VERB", False, {}),
                Token("להרים", "הרים", "VERB", False, {}),
                Token("יד", "יד", "NOUN", False, {}),
            ],
        ),
        s2_unp: AnalyzedSentence(
            s2_unp,
            [
                Token("הוא", "הוא", "PRON", False, {}),
                Token("ביקש", "ביקש", "VERB", False, {}),
                Token("להרים", "הרים", "VERB", False, {}),
                Token("היד", "יד", "NOUN", False, {}),
            ],
        ),
        s2_corrupt: AnalyzedSentence(
            s2_corrupt,
            [
                Token("הוא", "הוא", "PRON", False, {}),
                Token("ביקש", "ביקש", "VERB", False, {}),
                Token("לרמות", "רימה", "VERB", False, {}),
                Token("היד", "יד", "NOUN", False, {}),
            ],
        ),
    }

    seen_prompts: list[str] = []

    class TrackingCirc:
        def create_chat_completion(self, messages, temperature, max_tokens):
            prompt = messages[0]["content"]
            seen_prompts.append(prompt)
            if s2 in prompt:
                return {"choices": [{"message": {"content": s2_unp}}]}
            return {"choices": [{"message": {"content": s1}}]}

    tools = LadderTools(
        analyze_function=lambda texts: [
            analyses.get(t, AnalyzedSentence(t, [])) for t in texts
        ],
        validate_function=lambda pairs: [
            ValidationResult(True, [], 0.95) for _src, _out in pairs
        ],
        fallback_function=lambda sentence: SubstitutionResult(sentence.text, [], []),
        whitelist=wl,
        similarity_function=lambda srcs, outs: [0.95 for _ in srcs],
    )
    svc = SimplifierService(
        generator=FakeGenerator({s2_unp: [s2_corrupt]}),
        tools=tools,
        circumlocution=CircumlocutionModel(llm=TrackingCirc()),
    )
    res = svc.simplify_texts([f"{s1} {s2}"], level="beginner", pass_num=1)
    # Leading pronoun sentence received prior sentence context, and Stage 2
    # did not override Stage 1 with the corrupted verb s2_corrupt.
    assert s1 in seen_prompts[-1]
    assert s2_unp in res[0]["text"]
    assert s2_corrupt not in res[0]["text"]


def test_pass1_rejects_corrupted_verb_with_none_lemma() -> None:
    src = "הוא ביקש שיראה וירים יד."
    bad = "הוא ביקש שיראה וירמה יד."
    wl = frozenset({"ביקש", "הראה", "יד", "הרים"})
    analyses = {
        src: AnalyzedSentence(
            src,
            [
                Token("הוא", "הוא", "PRON", False, {}),
                Token("ביקש", "ביקש", "VERB", False, {"Tense": "Past"}),
                Token("שיראה", "הראה", "VERB", False, {"Tense": "Fut"}),
                Token("וירים", "הרים", "VERB", False, {"Tense": "Fut"}),
                Token("יד", "יד", "NOUN", False, {}),
            ],
        ),
        bad: AnalyzedSentence(
            bad,
            [
                Token("הוא", "הוא", "PRON", False, {}),
                Token("ביקש", "ביקש", "VERB", False, {"Tense": "Past"}),
                Token("שיראה", "הראה", "VERB", False, {"Tense": "Fut"}),
                Token("וירמה", None, "VERB", False, {"Tense": "Fut"}),
                Token("יד", "יד", "NOUN", False, {}),
            ],
        ),
    }
    tools = LadderTools(
        analyze_function=lambda texts: [analyses[t] for t in texts],
        validate_function=lambda pairs: [
            ValidationResult(True, [], 0.99) for _ in pairs
        ],
        fallback_function=lambda sentence: SubstitutionResult(sentence.text, [], []),
        whitelist=wl,
        similarity_function=lambda srcs, outs: [0.99 for _ in srcs],
    )
    svc = SimplifierService(generator=FakeGenerator({src: [bad]}), tools=tools)
    res = svc.simplify_texts([src], level="light", pass_num=1)
    assert res[0]["text"] == src
    assert res[0]["changed"] is False


def test_circumlocution_profile_allows_noun_paraphrase_and_court_descriptor() -> None:
    from hebsimp.validator import check_names_kept, check_pair, circumlocution_profile

    src = AnalyzedSentence(
        "התביעה הוגשה היום (חמישי) לבית משפט השלום בנצרת בגין עושק.",
        [
            Token("התביעה", "תביעה", "NOUN", False, {}),
            Token("הוגשה", "הוגש", "VERB", False, {"Tense": "Past"}),
            Token("חמישי", "חמישה", "PROPN", True, {}),
            Token("לבית", "בית", "NOUN", False, {}),
            Token("משפט", "משפט", "NOUN", False, {}),
            Token("השלום", "שלום", "PROPN", True, {}),
            Token("בנצרת", "נצרת", "PROPN", True, {}),
            Token("עושק", "עושק", "NOUN", False, {}),
        ],
    )
    out = AnalyzedSentence(
        "המדינה הגישה לבית המשפט בנצרת בקשה להעניש אותו כי עשה מעשים רעים.",
        [
            Token("המדינה", "מדינה", "NOUN", False, {}),
            Token("הגישה", "הגיש", "VERB", False, {"Tense": "Past"}),
            Token("לבית", "בית", "NOUN", False, {}),
            Token("המשפט", "משפט", "NOUN", False, {}),
            Token("בנצרת", "נצרת", "PROPN", True, {}),
            Token("מעשים", "מעשה", "NOUN", False, {}),
        ],
    )
    verdict = check_pair(src, out, 0.86, profile=circumlocution_profile())
    assert verdict.passed, verdict.failures
    # Person/place named שלום without "משפט" preceding it is still required.
    person_src = AnalyzedSentence(
        "שלום הגיע לירושלים.",
        [
            Token("שלום", "שלום", "PROPN", True, {}),
            Token("לירושלים", "ירושלים", "PROPN", True, {}),
        ],
    )
    assert check_names_kept(person_src, out) is not None


def test_circumlocution_word_catches_plural_root_echo_and_deterministic_sentence() -> (
    None
):
    from hebsimp.circumlocution import _echoes_target

    assert _echoes_target("כל היבשות והאזורים", "היבשת") is True
    assert _echoes_target("חלק גדול של העולם", "היבשת") is False

    seen_temps: list[float] = []

    class FakeCirc:
        def create_chat_completion(self, messages, temperature, max_tokens):
            seen_temps.append(temperature)
            return {"choices": [{"message": {"content": "טקסט פשוט."}}]}

    circ = CircumlocutionModel(llm=FakeCirc())
    assert circ.circumlocute_sentence("משפט קשה.", level="beginner") == "טקסט פשוט."
    assert seen_temps == [0.0]


def test_gguf_generator_normalizes_maqaf_before_prompting() -> None:
    from hebsimp.local_llm_generator import LlamaCppGenerator

    seen_msgs: list[str] = []

    class FakeLlama:
        def create_chat_completion(self, messages, temperature, max_tokens):
            seen_msgs.append(messages[1]["content"])
            return {"choices": [{"message": {"content": "<simple>אל-בטוף</simple>"}}]}

    gen = LlamaCppGenerator(
        llm=FakeLlama(),
        hard_words_function=lambda _s: [],
        system_prompt="sys",
    )
    out = gen.generate_candidates("ראש המועצה אל־בטוף.", allow_sampling=False)
    assert out == ["אל-בטוף"]
    assert "אל-בטוף" in seen_msgs[0]
    assert "\u05be" not in seen_msgs[0]


def test_a1_n1_escalation_and_distilled_student_fast_path() -> None:
    from hebsimp.server import _effective_level

    assert _effective_level("b1", 1) == "b1"
    assert _effective_level("b1", 2) == "a2"
    assert _effective_level("b1", 3) == "a1"
    assert _effective_level("light", 2) == "intermediate"

    class MultiLevelGen:
        name = "multi"
        supported_levels = frozenset({"a1", "a2", "b1", "b2"})

        def generate_candidates(
            self, sentence: str, allow_sampling: bool = True, level: str | None = None
        ) -> list[str]:
            return (
                ["הצורה הפשוטה והטובה."]
                if level == "a2" and sentence == "הקונסטלציה של הצורה."
                else []
            )

    svc, fake_circ = _make_service()
    assert fake_circ is not None
    svc.generator = MultiLevelGen()
    res = svc.simplify_texts(["הקונסטלציה של הצורה."], level="a2", pass_num=1)
    assert res[0]["text"] == "הצורה הפשוטה והטובה."
    assert fake_circ.calls == 0

    popup_html = (ROOT_DIR / "extension" / "popup.html").read_text(encoding="utf-8")
    for level in ("c1", "b2", "b1", "a2", "a1"):
        assert f'value="{level}"' in popup_html


def test_distilled_a2_allows_noun_paraphrase_bypassing_c1_noun_retention() -> None:
    src = "נאשמים דרשו תשלומים תוך ניצול מצוקת החברה."
    out = "אנשים דרשו כסף כי החברה הייתה במצב קשה."

    class UnpackMultiGen:
        name = "multi"
        supported_levels = frozenset({"a1", "a2", "b1", "b2"})

        def generate_candidates(
            self, sentence: str, allow_sampling: bool = True, level: str | None = None
        ) -> list[str]:
            return [out] if sentence == src and level == "a2" else []

    analyses = {
        src: AnalyzedSentence(
            src,
            [
                Token("נאשמים", "נאשם", "NOUN", False, {}),
                Token("דרשו", "דרש", "VERB", False, {"Tense": "Past"}),
                Token("תשלומים", "תשלום", "NOUN", False, {}),
                Token("ניצול", "ניצול", "NOUN", False, {}),
                Token("מצוקת", "מצוקה", "NOUN", False, {}),
                Token("החברה", "חברה", "NOUN", False, {}),
            ],
        ),
        out: AnalyzedSentence(
            out,
            [
                Token("אנשים", "אדם", "NOUN", False, {}),
                Token("דרשו", "דרש", "VERB", False, {"Tense": "Past"}),
                Token("כסף", "כסף", "NOUN", False, {}),
                Token("החברה", "חברה", "NOUN", False, {}),
                Token("הייתה", "היה", "VERB", False, {"Tense": "Past"}),
                Token("קשה", "קשה", "ADJ", False, {}),
            ],
        ),
    }
    tools = LadderTools(
        analyze_function=lambda texts: [analyses[t] for t in texts],
        validate_function=lambda pairs: [
            ValidationResult(True, [], 0.88) for _ in pairs
        ],
        fallback_function=lambda sentence: SubstitutionResult(sentence.text, [], []),
        whitelist=frozenset({"דרש", "אדם", "כסף", "חברה", "היה", "קשה"}),
        similarity_function=lambda srcs, outs: [0.88 for _ in srcs],
    )
    svc = SimplifierService(generator=UnpackMultiGen(), tools=tools)
    res = svc.simplify_texts([src], level="a2", pass_num=1)
    assert res[0]["text"] == out
    assert res[0]["changed"] is True


def test_word_circumlocution_strips_pirusho_unmatched_quotes_and_root_echo() -> None:
    rep, gloss = parse_word_circumlocution(
        (
            "החלפה: הבטחנו\n"
            'הסבר: הבטחנו" פירושו "אנחנו מתחייבים" או "אנחנו מבטיחים לעשות משהו'
        ),
        "התחייבנו",
    )
    assert rep == "הבטחנו"
    assert gloss == "הבטחנו"
    assert '"' not in gloss

    rep2, gloss2 = parse_word_circumlocution(
        '"התחייבנו" פירושו "הבטחנו לעשות משהו" או "הבטחנו"',
        "התחייבנו",
    )
    assert rep2 == "הבטחנו לעשות משהו"
    assert gloss2 == "הבטחנו לעשות משהו"


def test_server_warmup_health_and_api_key_auth(tmp_path: Path) -> None:
    svc, _ = _make_service(tmp_path=tmp_path)
    svc.api_key = "secret-prod-key"
    assert svc.ready is False
    svc.warmup()
    assert svc.ready is True

    httpd = create_server(svc, host="127.0.0.1", port=0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        port = httpd.server_address[1]
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/health", timeout=5) as resp:
            health = json.loads(resp.read().decode("utf-8"))
        assert health["status"] == "ok"
        assert health["ready"] is True
        assert health["auth_required"] is True

        req_no_auth = urllib.request.Request(
            f"{base}/simplify",
            data=json.dumps({"text": "הקונסטלציה של הצורה.", "level": "c1"}).encode(
                "utf-8"
            ),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(req_no_auth, timeout=5)
            raise AssertionError("Expected HTTP 401")
        except urllib.error.HTTPError as err:
            assert err.code == 401

        req_ok = urllib.request.Request(
            f"{base}/simplify",
            data=json.dumps({"text": "הקונסטלציה של הצורה.", "level": "c1"}).encode(
                "utf-8"
            ),
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer secret-prod-key",
            },
            method="POST",
        )
        with urllib.request.urlopen(req_ok, timeout=5) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        assert body["text"] == "הצורה הפשוטה והטובה."
    finally:
        httpd.shutdown()
        httpd.server_close()
