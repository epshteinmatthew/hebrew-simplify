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

from collections.abc import Callable
from dataclasses import dataclass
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


@dataclass(frozen=True)
class LlamaCppGenerator:
    """Offline GGUF causal LM via llama-cpp-python (runs on CPU / Vulkan)."""

    llm: Any
    hard_words_function: HardWordsFunction
    system_prompt: str
    n_ctx: int = 2048
    name: str = "gguf"

    @classmethod
    def load(
        cls,
        gguf_path: Any,
        hard_words_function: HardWordsFunction,
        system_prompt: str | None = None,
        n_ctx: int = 2048,
        n_threads: int | None = None,
    ) -> "LlamaCppGenerator":
        import os
        from pathlib import Path

        from llama_cpp import Llama

        path = Path(gguf_path)
        if not path.exists():
            raise FileNotFoundError(
                f"GGUF model not found at {path}. Pass --gguf <path/to/model.gguf>."
            )
        threads = n_threads or max(1, (os.cpu_count() or 4) // 2)
        llm = Llama(
            model_path=str(path),
            n_ctx=n_ctx,
            n_threads=threads,
            seed=RANDOM_SEED,
            verbose=False,
        )
        return cls(
            llm=llm,
            hard_words_function=hard_words_function,
            system_prompt=system_prompt or STUDENT_SYSTEM_PROMPT,
            n_ctx=n_ctx,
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

    def generate_candidates(
        self, sentence: str, allow_sampling: bool = True
    ) -> list[str]:
        normalized_input = sentence.replace("\u05be", "-")
        prompt = format_student_user_message(normalized_input, level="intermediate")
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
