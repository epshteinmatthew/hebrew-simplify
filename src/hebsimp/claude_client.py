"""Call the Claude API to simplify one sentence, and price the usage.

The API key is read from .env and passed to the client explicitly. It is
never put in os.environ, because Claude Code would then bill that key for
its own use.

Example:
    client = make_client()
    simplify_once(client, "claude-opus-5-5", system_prompt, user_message)
    ->  GenerationResult(text="...", stop_reason="end_turn",
                         input_tokens=80, output_tokens=150, ...)

Sampling parameters (temperature) are not sent: the current models reject
them with a 400. Thinking cannot be turned off on claude-opus-5-5, so every
request sets a low effort instead (GENERATION_EFFORT).
"""

from dataclasses import dataclass
from datetime import UTC, datetime

import anthropic
from dotenv import dotenv_values

from hebsimp.config import (
    BATCH_PRICE_FACTOR,
    DATA_DIR,
    GENERATION_EFFORT,
    GENERATION_MAX_TOKENS,
    MODEL_PRICES_PER_MTOK,
    PROMPT_CACHE_TTL,
    REHEARSAL,
    REPO_ROOT,
)
from hebsimp.jsonl_io import append_jsonl, read_jsonl

ENV_PATH = REPO_ROOT / ".env"
# One line per paid call or fetched batch, with its actual cost.
SPEND_LEDGER_PATH = DATA_DIR / "spend_ledger.jsonl"
API_KEY_NAME = "ANTHROPIC_API_KEY"
TOKENS_PER_MILLION = 1_000_000


@dataclass(frozen=True)
class GenerationResult:
    """The text of one response and the usage it was billed for."""

    text: str
    stop_reason: str | None
    # Uncached input tokens.
    input_tokens: int
    output_tokens: int
    cache_read_input_tokens: int
    cache_creation_input_tokens: int


def load_api_key() -> str:
    """Return the API key from .env, without touching the environment."""
    values = dotenv_values(ENV_PATH)
    key = values.get(API_KEY_NAME)
    if not key:
        raise RuntimeError(
            f"No {API_KEY_NAME} in {ENV_PATH}. Copy .env.example to .env and "
            "put your key there."
        )
    return key


def make_client() -> anthropic.Anthropic:
    """Return a client that uses the .env key and the SDK's default retries.

    In rehearsal mode, return the fake client instead: no key, no network.
    """
    if REHEARSAL:
        from hebsimp.fakes import FakeClaudeClient

        return FakeClaudeClient()
    return anthropic.Anthropic(api_key=load_api_key())


def request_params(model: str, system_prompt: str, user_message: str) -> dict:
    """Return the Messages API parameters shared by single and batch calls."""
    return {
        "model": model,
        "max_tokens": GENERATION_MAX_TOKENS,
        "output_config": {"effort": GENERATION_EFFORT},
        "system": [
            {
                "type": "text",
                "text": system_prompt,
                "cache_control": {"type": "ephemeral", "ttl": PROMPT_CACHE_TTL},
            }
        ],
        "messages": [{"role": "user", "content": user_message}],
    }


def result_from_message(message) -> GenerationResult:
    """Return the text blocks joined and the usage of an API message."""
    texts = []
    for block in message.content:
        if block.type == "text":
            texts.append(block.text)
    usage = message.usage
    return GenerationResult(
        text="".join(texts),
        stop_reason=message.stop_reason,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cache_read_input_tokens=usage.cache_read_input_tokens or 0,
        cache_creation_input_tokens=usage.cache_creation_input_tokens or 0,
    )


def simplify_once(
    client: anthropic.Anthropic, model: str, system_prompt: str, user_message: str
) -> GenerationResult:
    """Send one request through the normal Messages API."""
    message = client.messages.create(
        **request_params(model, system_prompt, user_message)
    )
    return result_from_message(message)


def cost_usd(result: GenerationResult, model: str, batch: bool) -> float:
    """Return what the result's usage costs in US dollars."""
    input_price, output_price, read_price, write_price = MODEL_PRICES_PER_MTOK[model]
    dollars = (
        result.input_tokens * input_price
        + result.output_tokens * output_price
        + result.cache_read_input_tokens * read_price
        + result.cache_creation_input_tokens * write_price
    ) / TOKENS_PER_MILLION
    if batch:
        dollars *= BATCH_PRICE_FACTOR
    return dollars


def record_spend(step: str, model: str, usd: float, requests: int) -> None:
    """Append the actual cost of a call or of a fetched batch to the ledger."""
    entry = {
        "step": step,
        "model": model,
        "usd": round(usd, 6),
        "requests": requests,
        "at": datetime.now(UTC).isoformat(),
    }
    append_jsonl(SPEND_LEDGER_PATH, entry)


def total_spend() -> float:
    """Return the sum of every ledger entry (US dollars)."""
    if not SPEND_LEDGER_PATH.exists():
        return 0.0
    return sum(entry["usd"] for entry in read_jsonl(SPEND_LEDGER_PATH))
