"""Fake stand-ins for the parts that cost money or need a GPU, for rehearsal.

- FakeClaudeClient: the same method names and result shapes as the parts of
  the Anthropic SDK this code uses (messages.create, messages.count_tokens,
  messages.batches.create / retrieve / results). The fake "teacher" writes
  its simplification by running the real fallback on the sentence, so some
  outputs pass the validator and some do not. Batches are kept on disk
  (rehearsal/data/fake_batches/), because each 04_generate.py subcommand
  runs in its own process.
- FakeLocalLLM: a Generator that also returns the fallback's output.

Example:
    client = FakeClaudeClient()
    client.messages.create(model=..., system=..., messages=[...])
    ->  message with .content[0].text, .stop_reason "end_turn", .usage

Nothing here calls the network or a paid service.
"""

import functools
import json
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from hebsimp.config import DATA_DIR

FAKE_BATCHES_DIR = DATA_DIR / "fake_batches"
SENTENCE_TAG = re.compile(r"<sentence>(.*?)</sentence>", re.DOTALL)
# Characters per fake token, for plausible usage numbers.
CHARACTERS_PER_TOKEN = 3
# In a first-round batch, every request whose position is a multiple of this
# "expires", so the rehearsal exercises the retry round (count).
EXPIRE_EVERY = 25


# The pilot calls the client from several threads; the models and the
# analyzer's disk cache are not safe to use from more than one at a time.
MODEL_LOCK = threading.Lock()


@functools.cache
def fallback_output(sentence: str) -> str:
    from hebsimp.analyzer import analyze
    from hebsimp.substitutor import real_fallback_tools, substitute_hard_words

    analyzed = analyze([sentence], show_progress=False)[0]
    return substitute_hard_words(analyzed, real_fallback_tools()).text


def fake_teacher_output(sentence: str) -> str:
    """Return the real fallback's output for the sentence (the fake teacher)."""
    with MODEL_LOCK:
        return fallback_output(sentence)


def sentence_of(user_message: str) -> str:
    match = SENTENCE_TAG.search(user_message)
    return match.group(1) if match else user_message


def fake_tokens(text: str) -> int:
    return max(1, len(text) // CHARACTERS_PER_TOKEN)


def system_text(system) -> str:
    """Return the system prompt text, given as a string or as text blocks."""
    if isinstance(system, str):
        return system
    return "".join(block["text"] for block in system)


def fake_message(system, user_message: str) -> SimpleNamespace:
    """Return a message shaped like the SDK's, with the fake teacher's text."""
    text = fake_teacher_output(sentence_of(user_message))
    usage = SimpleNamespace(
        input_tokens=fake_tokens(system_text(system) + user_message),
        output_tokens=fake_tokens(text),
        cache_read_input_tokens=0,
        cache_creation_input_tokens=0,
    )
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)],
        stop_reason="end_turn",
        usage=usage,
    )


class FakeMessages:
    def __init__(self) -> None:
        self.batches = FakeBatches()

    def create(self, model: str, system, messages: list[dict], **params):
        return fake_message(system, messages[-1]["content"])

    def count_tokens(self, model: str, system, messages: list[dict]):
        return SimpleNamespace(
            input_tokens=fake_tokens(system_text(system) + messages[-1]["content"])
        )


class FakeBatches:
    """Batches that end at once; state is kept in files between processes."""

    def __init__(self, folder: Path = FAKE_BATCHES_DIR) -> None:
        self.folder = folder

    def path(self, batch_id: str) -> Path:
        return self.folder / f"{batch_id}.json"

    def ids_seen_before(self) -> set[str]:
        seen = set()
        for path in self.folder.glob("*.json"):
            for request in json.loads(path.read_text(encoding="utf-8")):
                seen.add(request["custom_id"])
        return seen

    def create(self, requests: list[dict]):
        self.folder.mkdir(parents=True, exist_ok=True)
        batch_id = f"fakebatch_{len(list(self.folder.glob('*.json'))) + 1:03d}"
        seen = self.ids_seen_before()
        stored = []
        for index, request in enumerate(requests):
            # A request seen in an earlier batch is a retry; it always succeeds.
            expires = index % EXPIRE_EVERY == 0 and request["custom_id"] not in seen
            stored.append({**request, "expires": expires})
        self.path(batch_id).write_text(json.dumps(stored, ensure_ascii=False))
        return SimpleNamespace(id=batch_id)

    def load(self, batch_id: str) -> list[dict]:
        return json.loads(self.path(batch_id).read_text(encoding="utf-8"))

    def retrieve(self, batch_id: str):
        requests = self.load(batch_id)
        expired = sum(1 for request in requests if request["expires"])
        counts = SimpleNamespace(
            processing=0,
            succeeded=len(requests) - expired,
            errored=0,
            canceled=0,
            expired=expired,
        )
        return SimpleNamespace(
            id=batch_id, processing_status="ended", request_counts=counts
        )

    def results(self, batch_id: str):
        for request in self.load(batch_id):
            if request["expires"]:
                result = SimpleNamespace(type="expired")
            else:
                params = request["params"]
                message = fake_message(
                    params["system"], params["messages"][-1]["content"]
                )
                result = SimpleNamespace(type="succeeded", message=message)
            yield SimpleNamespace(custom_id=request["custom_id"], result=result)


class FakeClaudeClient:
    """Stands in for anthropic.Anthropic in rehearsal mode."""

    def __init__(self) -> None:
        self.messages = FakeMessages()


@dataclass(frozen=True)
class FakeLocalLLM:
    """Stands in for the local LLM generator: returns the fallback's output."""

    name: str = "local_llm"

    def generate_candidates(self, sentence: str) -> list[str]:
        output = fake_teacher_output(sentence)
        return [output] if output != sentence else []
