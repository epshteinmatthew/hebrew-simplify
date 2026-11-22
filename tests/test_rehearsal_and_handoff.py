"""Fast tests for rehearsal mode, the fakes, the bundles and the metrics."""

import os
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import hebsimp.fakes as fakes
from hebsimp import config, handoff
from hebsimp.eval_report import rating_rows
from hebsimp.evaluation import SystemOutput, length_ratio, share_unchanged
from hebsimp.seq2seq_data import percentile, round_up_to_multiple


def config_value(name: str, environment: dict) -> str:
    code = f"from hebsimp import config; print(config.{name})"
    result = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, **environment},
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def test_rehearsal_mode_moves_every_output_under_rehearsal() -> None:
    environment = {config.REHEARSAL_ENV_VAR: "1"}
    for name in ("DATA_DIR", "MODELS_DIR", "REPORTS_DIR", "FEWSHOT_PATH"):
        assert config_value(name, environment).startswith(str(config.REHEARSAL_ROOT))
    assert config_value("SOURCES_PER_BUCKET", environment) == str(
        config.REHEARSAL_SIZES.sources_per_bucket
    )


def test_full_mode_is_the_default() -> None:
    environment = {config.REHEARSAL_ENV_VAR: "0"}
    assert config_value("DATA_DIR", environment) == str(config.REPO_ROOT / "data")


def test_fake_batches_round_trip_and_retry(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(fakes, "fake_teacher_output", lambda text: text + "!")
    batches = fakes.FakeBatches(tmp_path)
    requests = []
    for number in range(3):
        message = f"<sentence>s{number}</sentence>"
        params = {"system": "rules", "messages": [{"role": "user", "content": message}]}
        requests.append({"custom_id": f"id{number}", "params": params})
    first = batches.create(requests)
    results = list(batches.results(first.id))
    assert [r.result.type for r in results] == ["expired", "succeeded", "succeeded"]
    assert results[1].result.message.content[0].text == "s1!"
    assert batches.retrieve(first.id).request_counts.expired == 1
    retry = batches.create(requests[:1])
    assert [r.result.type for r in batches.results(retry.id)] == ["succeeded"]


def test_bundle_never_contains_env(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(handoff, "RUN_ROOT", tmp_path)
    keep = tmp_path / "data" / "whitelist.txt"
    secret = tmp_path / ".env"
    keep.parent.mkdir()
    keep.write_text("x")
    secret.write_text("ANTHROPIC_API_KEY=secret")
    bundle = tmp_path / "bundle.tar.gz"
    handoff.write_tarball(bundle, [keep, secret], force=False)
    with tarfile.open(bundle) as tar:
        assert tar.getnames() == ["data/whitelist.txt"]


def test_percentile_and_rounding() -> None:
    values = list(range(1, 101))
    assert percentile(values, 50) == 50
    assert percentile(values, 99) == 99
    assert round_up_to_multiple(77) == 80
    assert round_up_to_multiple(80) == 80


def output(source: str, text: str, system: str = "s") -> SystemOutput:
    return SystemOutput(system, "test", source, source, text, 2, None, 0.1)


def test_unchanged_share_and_length_ratio() -> None:
    outputs = [output("a b", "a b"), output("c d", "c d e f")]
    assert share_unchanged(outputs) == 0.5
    assert length_ratio(outputs) == 1.5


def test_rating_sheet_hides_system_names() -> None:
    by_system = {
        "fallback_only": [output("x", "one", "fallback_only")],
        "seq2seq_hybrid": [output("x", "two", "seq2seq_hybrid")],
    }
    sheet, key = rating_rows(by_system, ["x"])
    assert len(sheet) == 2
    for row in sheet:
        assert "fallback" not in str(row) and "seq2seq" not in str(row)
    assert {row[2] for row in key} == {"fallback_only", "seq2seq_hybrid"}


def test_fake_client_message_shape(monkeypatch) -> None:
    monkeypatch.setattr(fakes, "fake_teacher_output", lambda text: "out")
    message = fakes.FakeClaudeClient().messages.create(
        model="m",
        system=[{"text": "rules"}],
        messages=[{"content": "<sentence>a</sentence>"}],
    )
    assert message.stop_reason == "end_turn"
    assert message.content[0].text == "out"
    assert isinstance(message.usage, SimpleNamespace)
