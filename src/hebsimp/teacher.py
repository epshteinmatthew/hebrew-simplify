"""Shared open-weight teacher batch inference helpers (local HuggingFace or HTTP)."""

from __future__ import annotations

import json
import re
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from hebsimp.pair_filter import clean_output

TEACHER_MAX_NEW_TOKENS = 192


def extract_teacher_reply(raw: str) -> str:
    """Keep only the first clean rewrite before any stray tags or blank lines."""
    if "</think>" in raw:
        raw = raw.split("</think>", 1)[1]
    text = raw.split("</simple>")[0].split("<level>")[0].split("<sentence>")[0]
    text = re.sub(r"</?[a-zA-Z_]*>?$", "", text.strip())
    first_para = text.strip().splitlines()[0] if text.strip() else ""
    return clean_output(first_para)


def load_http_batcher(
    teacher_url: str,
    max_workers: int = 16,
    max_tokens: int = TEACHER_MAX_NEW_TOKENS,
    postprocess: Callable[[str], str] = extract_teacher_reply,
):
    """Query an OpenAI-compatible server (e.g. CUDA llama-server) in parallel."""
    endpoint = teacher_url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint = f"{endpoint}/chat/completions"

    def one(system_prompt: str, user_message: str) -> str:
        payload = json.dumps(
            {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
                "temperature": 0.0,
                "max_tokens": max_tokens,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        content = body["choices"][0]["message"]["content"] or ""
        return postprocess(content)

    def generate_batch(system_prompt: str, user_messages: list[str]) -> list[str]:
        workers = max(1, min(max_workers, len(user_messages)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(lambda m: one(system_prompt, m), user_messages))

    return generate_batch


def load_local_teacher_batcher(
    model_name: str,
    revision: str | None,
    load_4bit: bool,
    max_tokens: int = TEACHER_MAX_NEW_TOKENS,
    postprocess: Callable[[str], str] = extract_teacher_reply,
):
    """Load an open-weight HuggingFace CausalLM and decode prompts greedily."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    options: dict = {"dtype": torch.bfloat16, "device_map": "auto"}
    if load_4bit:
        from transformers import BitsAndBytesConfig

        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16
        )
    rev_kwargs = {"revision": revision} if revision else {}
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, trust_remote_code=True, **rev_kwargs
    )
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        model_name, trust_remote_code=True, **rev_kwargs, **options
    )
    model.eval()

    def render_prompt(system_prompt: str, user_message: str) -> str:
        try:
            return tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
                add_generation_prompt=True,
                tokenize=False,
            )
        except Exception:
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": f"{system_prompt}\n\n{user_message}"}],
                add_generation_prompt=True,
                tokenize=False,
            )

    def generate_batch(system_prompt: str, user_messages: list[str]) -> list[str]:
        prompts = [render_prompt(system_prompt, msg) for msg in user_messages]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        prompt_len = inputs["input_ids"].shape[-1]
        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=max_tokens,
                pad_token_id=tokenizer.pad_token_id,
            )
        replies = []
        for row in outputs:
            text = tokenizer.decode(row[prompt_len:], skip_special_tokens=True)
            replies.append(postprocess(text))
        return replies

    return generate_batch
