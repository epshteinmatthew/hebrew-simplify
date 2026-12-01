"""An off-the-shelf Hebrew instruct model (DictaLM) as a Generator.

Two attempts per sentence: the plain user message, then the message with
the sentence's off-list lemmas listed as words to replace. The system
prompt is the same one Claude was given. Greedy decoding, the model's own
chat template, then clean_output; no sampling.

Example:
    generator = LocalLLMGenerator.load(load_in_4bit=False)
    generator.generate_candidates(<sentence>)  ->  [<attempt 1>, <attempt 2>]

This module was never run against the real model during the build (it
needs a GPU); it first meets it in runbook step G7.
"""

import json
import os
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from hebsimp.config import (
    LOCAL_LLM_MAX_NEW_TOKENS,
    LOCAL_LLM_MODEL,
    LOCAL_LLM_REVISION,
    RANDOM_SEED,
)
from hebsimp.news_pipeline import STUDENT_SYSTEM_PROMPT, format_student_user_message
from hebsimp.pair_filter import clean_output
from hebsimp.prompt import build_message_for_text, build_system_prompt

# sentence -> its off-list lemmas, for the second attempt.
HardWordsFunction = Callable[[str], list[str]]


def chat_messages(system_prompt: str, user_message: str) -> list[dict]:
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message},
    ]


def attempt_messages(sentence: str, hard_words: list[str]) -> list[str]:
    """Return the user message of each attempt: plain, then with hard words."""
    messages = [build_message_for_text(sentence)]
    if hard_words:
        messages.append(build_message_for_text(sentence, hard_words))
    return messages


@dataclass(frozen=True)
class LocalLLMGenerator:
    """A causal language model with a chat template, and its tokenizer."""

    model: Any
    tokenizer: Any
    hard_words_function: HardWordsFunction
    system_prompt: str
    name: str = "local_llm"

    @classmethod
    def load(
        cls, hard_words_function: HardWordsFunction, load_in_4bit: bool = False
    ) -> "LocalLLMGenerator":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        options: dict[str, Any] = {"dtype": torch.bfloat16, "device_map": "auto"}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            options["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16
            )
        tokenizer = AutoTokenizer.from_pretrained(
            LOCAL_LLM_MODEL, revision=LOCAL_LLM_REVISION, trust_remote_code=True
        )
        model = AutoModelForCausalLM.from_pretrained(
            LOCAL_LLM_MODEL,
            revision=LOCAL_LLM_REVISION,
            trust_remote_code=True,
            **options,
        )
        model.eval()
        return cls(model, tokenizer, hard_words_function, build_system_prompt())

    def complete(self, user_message: str) -> str:
        """Return the model's cleaned reply to one user message (greedy)."""
        messages = chat_messages(self.system_prompt, user_message)
        input_ids = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        ).to(self.model.device)
        with torch.inference_mode():
            output = self.model.generate(
                input_ids,
                do_sample=False,
                max_new_tokens=LOCAL_LLM_MAX_NEW_TOKENS,
            )
        new_tokens = output[0][input_ids.shape[-1] :]
        return clean_output(self.tokenizer.decode(new_tokens, skip_special_tokens=True))

    def generate_candidates(self, sentence: str) -> list[str]:
        candidates = []
        for message in attempt_messages(sentence, self.hard_words_function(sentence)):
            reply = self.complete(message)
            if reply and reply not in candidates:
                candidates.append(reply)
        return candidates


def read_model_meta(
    meta_path: Path | None,
) -> tuple[frozenset[str], frozenset[str]]:
    """Read supported (levels, tasks) from model_meta.json when present."""
    if meta_path is not None and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        raw_levels = meta.get("levels")
        levels = (
            frozenset(str(lv).lower() for lv in raw_levels)
            if isinstance(raw_levels, list) and raw_levels
            else frozenset({"intermediate"})
        )
        raw_tasks = meta.get("tasks")
        tasks = (
            frozenset(str(t).lower() for t in raw_tasks)
            if isinstance(raw_tasks, list) and raw_tasks
            else frozenset({"simplify"})
        )
        return levels, tasks
    return frozenset({"intermediate"}), frozenset({"simplify"})


def read_supported_levels(meta_path: Path | None) -> frozenset[str]:
    """Read supported proficiency rungs from model_meta.json when present."""
    return read_model_meta(meta_path)[0]


def gpu_offload_supported() -> bool:
    """Return True if installed llama_cpp wheel supports CUDA/Vulkan/Metal offload."""
    try:
        import llama_cpp

        return bool(llama_cpp.llama_supports_gpu_offload())
    except Exception:
        return False


def resolve_gpu_layers(n_gpu_layers: int | None = None) -> int:
    """Pick llama.cpp n_gpu_layers from explicit arg, env, or GPU auto-detect."""
    if n_gpu_layers is not None:
        return int(n_gpu_layers)
    env_val = os.environ.get("HEBSIMP_GPU_LAYERS", "").strip()
    if env_val:
        return int(env_val)
    return -1 if gpu_offload_supported() else 0


def post_chat_completion(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.0,
    max_tokens: int = LOCAL_LLM_MAX_NEW_TOKENS,
    api_key: str = "",
    timeout_s: float = 60.0,
) -> str:
    """Call an OpenAI-compatible /chat/completions endpoint (vLLM / llama-server)."""
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
    ).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return (data["choices"][0]["message"]["content"] or "").strip()


class _StudentChatMixin:
    """Shared level routing and greedy-first candidate generation for 1.7B students."""

    hard_words_function: HardWordsFunction
    system_prompt: str
    supported_levels: frozenset[str]
    supported_tasks: frozenset[str] = frozenset({"simplify"})

    def complete(
        self,
        user_message: str,
        temperature: float = 0.0,
        max_tokens: int = LOCAL_LLM_MAX_NEW_TOKENS,
    ) -> str:
        raise NotImplementedError

    def resolve_prompt_level(self, requested: str | None) -> str:
        """Pick requested level if the model learned it, else fall back safely."""
        req = (requested or "intermediate").strip().lower()
        if req == "n1":
            req = "c1"
        if req in self.supported_levels:
            return req
        if "b1" in self.supported_levels and req in ("intermediate", "b1"):
            return "b1"
        if "b2" in self.supported_levels and req in ("light", "b2", "c1"):
            return "b2"
        if "a2" in self.supported_levels and req in ("beginner", "a2"):
            return "a2"
        if "intermediate" in self.supported_levels:
            return "intermediate"
        return sorted(self.supported_levels)[0]

    def generate_candidates(
        self,
        sentence: str,
        allow_sampling: bool = True,
        level: str | None = None,
    ) -> list[str]:
        normalized_input = sentence.replace("\u05be", "-")
        prompt_level = self.resolve_prompt_level(level)
        prompt = format_student_user_message(normalized_input, level=prompt_level)
        cap = min(LOCAL_LLM_MAX_NEW_TOKENS, max(72, len(normalized_input.split()) * 5))
        first = self.complete(prompt, temperature=0.0, max_tokens=cap)
        candidates = [first] if first else []
        if allow_sampling and (
            self.hard_words_function(sentence)
            or first.strip() == normalized_input.strip()
        ):
            second = self.complete(prompt, temperature=0.35, max_tokens=cap)
            if second and second not in candidates:
                candidates.append(second)
        return candidates


@dataclass(frozen=True)
class LlamaCppGenerator(_StudentChatMixin):
    """Offline GGUF causal LM via llama-cpp-python (CPU, CUDA, or Vulkan)."""

    llm: Any
    hard_words_function: HardWordsFunction
    system_prompt: str
    n_ctx: int = 1024
    name: str = "gguf"
    supported_levels: frozenset[str] = frozenset({"intermediate"})
    supported_tasks: frozenset[str] = frozenset({"simplify"})

    @classmethod
    def load(
        cls,
        gguf_path: Any,
        hard_words_function: HardWordsFunction,
        system_prompt: str | None = None,
        n_ctx: int = 1024,
        n_threads: int | None = None,
        n_gpu_layers: int | None = None,
    ) -> "LlamaCppGenerator":
        from llama_cpp import Llama

        path = Path(gguf_path)
        if not path.exists():
            raise FileNotFoundError(
                f"GGUF model not found at {path}. Pass --gguf <path/to/model.gguf>."
            )
        supported_levels, supported_tasks = read_model_meta(
            path.with_name("model_meta.json")
        )
        threads = n_threads or max(1, (os.cpu_count() or 4) // 2)
        gpu_layers = resolve_gpu_layers(n_gpu_layers)
        llm = Llama(
            model_path=str(path),
            n_ctx=n_ctx,
            n_threads=threads,
            n_gpu_layers=gpu_layers,
            seed=RANDOM_SEED,
            verbose=False,
        )
        return cls(
            llm=llm,
            hard_words_function=hard_words_function,
            system_prompt=system_prompt or STUDENT_SYSTEM_PROMPT,
            n_ctx=n_ctx,
            supported_levels=supported_levels,
            supported_tasks=supported_tasks,
        )

    def complete(
        self,
        user_message: str,
        temperature: float = 0.0,
        max_tokens: int = LOCAL_LLM_MAX_NEW_TOKENS,
    ) -> str:
        messages = chat_messages(self.system_prompt, user_message)
        response = self.llm.create_chat_completion(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        raw = response["choices"][0]["message"]["content"] or ""
        return clean_output(raw)


@dataclass(frozen=True)
class RemoteLLMGenerator(_StudentChatMixin):
    """Remote OpenAI-compatible 1.7B student backend (vLLM or GPU llama-server)."""

    base_url: str
    model: str
    hard_words_function: HardWordsFunction
    system_prompt: str = STUDENT_SYSTEM_PROMPT
    api_key: str = ""
    timeout_s: float = 60.0
    name: str = "remote"
    supported_levels: frozenset[str] = frozenset({"a1", "a2", "b1", "b2"})
    supported_tasks: frozenset[str] = frozenset({"simplify"})

    def complete(
        self,
        user_message: str,
        temperature: float = 0.0,
        max_tokens: int = LOCAL_LLM_MAX_NEW_TOKENS,
    ) -> str:
        raw = post_chat_completion(
            self.base_url,
            self.model,
            chat_messages(self.system_prompt, user_message),
            temperature=temperature,
            max_tokens=max_tokens,
            api_key=self.api_key,
            timeout_s=self.timeout_s,
        )
        return clean_output(raw)
