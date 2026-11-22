"""The fine-tuned mT5 model as a Generator (see generators.py).

Beam search with NUM_BEAMS beams, returning the top NUM_CANDIDATES
distinct outputs, best first. No sampling, so the same input always gives
the same output. The model is loaded once, in evaluation mode.

Example:
    generator = Seq2SeqGenerator.load(MODELS_DIR / "best")
    generator.generate_candidates(<sentence>)  ->  [<best rewrite>, ...]
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from hebsimp.config import (
    MAX_SOURCE_TOKENS,
    MAX_TARGET_TOKENS,
    MODELS_DIR,
    NUM_BEAMS,
    NUM_CANDIDATES,
)
from hebsimp.device import detect_device

DEFAULT_MODEL_DIR = MODELS_DIR / "best"
# Sentences per generation batch (count); beams multiply the memory used.
GENERATION_BATCH_SIZE = 16


def distinct_in_order(texts: list[str]) -> list[str]:
    """Return texts without repeats or empty strings, keeping the first of each."""
    kept = []
    for text in texts:
        text = text.strip()
        if text and text not in kept:
            kept.append(text)
    return kept


@dataclass(frozen=True)
class Seq2SeqGenerator:
    """A trained sequence-to-sequence model and its tokenizer."""

    model: Any
    tokenizer: Any
    device: str
    name: str = "seq2seq"
    num_candidates: int = NUM_CANDIDATES

    @classmethod
    def load(cls, model_dir: Path = DEFAULT_MODEL_DIR) -> "Seq2SeqGenerator":
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        if not model_dir.exists():
            raise FileNotFoundError(
                f"{model_dir} not found. Train a model (scripts/gpu_2_train.py) "
                "and pick a checkpoint (scripts/gpu_3_pick_checkpoint.py) first."
            )
        device = detect_device()
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_dir).to(device)
        model.eval()
        return cls(model=model, tokenizer=tokenizer, device=device)

    def generate_many(self, sentences: list[str]) -> list[list[str]]:
        """Return the candidates for each sentence, best first."""
        results = []
        for start in range(0, len(sentences), GENERATION_BATCH_SIZE):
            batch = sentences[start : start + GENERATION_BATCH_SIZE]
            results.extend(self.generate_batch(batch))
        return results

    def generate_batch(self, sentences: list[str]) -> list[list[str]]:
        inputs = self.tokenizer(
            sentences,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_SOURCE_TOKENS,
        ).to(self.device)
        returned = min(self.num_candidates, NUM_BEAMS)
        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                num_beams=NUM_BEAMS,
                num_return_sequences=returned,
                do_sample=False,
                max_new_tokens=MAX_TARGET_TOKENS,
            )
        texts = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
        grouped = []
        for index in range(len(sentences)):
            group = texts[index * returned : (index + 1) * returned]
            grouped.append(distinct_in_order(group))
        return grouped

    def generate_candidates(self, sentence: str) -> list[str]:
        return self.generate_many([sentence])[0]
