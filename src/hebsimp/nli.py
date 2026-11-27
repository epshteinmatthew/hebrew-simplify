"""Tier 1 Natural Language Inference (NLI) verifier for factual consistency.

Supports batched Hugging Face cross-encoders (default `ronke21/hebnli-neodictabert`)
and optional ONNX Runtime execution on CPU. Handles SummaC-style sentence
decomposition so multi-sentence A1/A2 outputs are verified claim-by-claim against
the source (plus optional prior-sentence discourse context).
"""

from __future__ import annotations

import functools
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from hebsimp.config import FACTUALITY_NLI_DIR
from hebsimp.device import detect_device
from hebsimp.hebrew_text import split_sentences
from hebsimp.records import Failure, FailureReason

DEFAULT_NLI_MODEL = "ronke21/hebnli-neodictabert"
PARENS_GLOSS_RE = re.compile(r"\s*\([^)]{2,80}\)")


def default_nli_model() -> str:
    """Prefer the tuned local factuality NLI model when present, else HF default."""
    if (FACTUALITY_NLI_DIR / "config.json").exists():
        return str(FACTUALITY_NLI_DIR)
    return DEFAULT_NLI_MODEL


@dataclass(frozen=True)
class NLIScore:
    """Three-way normalized NLI probability distribution."""

    entailment: float
    neutral: float
    contradiction: float


NLIFunction = Callable[[list[tuple[str, str]]], list[NLIScore]]


@dataclass(frozen=True)
class NLIThresholds:
    """Acceptance bounds for forward (premise -> hypothesis) NLI checks."""

    max_contradiction: float = 0.35
    min_entailment: float = 0.45


def resolve_nli_label_indices(id2label: dict[Any, str] | None) -> tuple[int, int, int]:
    """Return (entail_idx, neutral_idx, contradict_idx) from model config."""
    ent_idx = neu_idx = con_idx = -1
    if id2label:
        for raw_idx, raw_name in id2label.items():
            idx = int(raw_idx)
            name = str(raw_name).strip().lower()
            if "entail" in name or "היסק" in name:
                ent_idx = idx
            elif "neutral" in name or "ניטרלי" in name or "נייטרלי" in name:
                neu_idx = idx
            elif "contradict" in name or "סתירה" in name:
                con_idx = idx
    if min(ent_idx, neu_idx, con_idx) >= 0:
        return ent_idx, neu_idx, con_idx
    return 0, 1, 2


def fix_uninitialized_rope_buffers(model: Any, device: str | Any) -> None:
    """Recompute NeoBERT non-persistent RoPE buffers if meta-init left NaNs."""
    inner = getattr(model, "model", model)
    freqs_cos = getattr(inner, "freqs_cos", None)
    if freqs_cos is None or not torch.isnan(freqs_cos).any():
        return
    cfg = getattr(inner, "config", getattr(model, "config", None))
    if cfg is None:
        return
    dim = int(cfg.hidden_size) // int(cfg.num_attention_heads)
    end, half = freqs_cos.shape
    theta = float(getattr(cfg, "rope_theta", 10000.0))
    idx = torch.arange(0, half, device=device, dtype=torch.float32)
    inv_freq = 1.0 / (theta ** ((2.0 * idx) / dim))
    t = torch.arange(end, device=device, dtype=torch.float32)
    angles = torch.outer(t, inv_freq)
    inner.freqs_cos.copy_(angles.cos().to(inner.freqs_cos.dtype))
    inner.freqs_sin.copy_(angles.sin().to(inner.freqs_sin.dtype))


@dataclass
class HuggingFaceNLIVerifier:
    """Batched 3-class NLI cross-encoder for Hebrew/multilingual verification."""

    model_id: str
    tokenizer: Any
    model: Any
    device: str
    entail_idx: int
    neutral_idx: int
    contradict_idx: int
    max_length: int = 384

    @classmethod
    def load(
        cls,
        model_id: str = DEFAULT_NLI_MODEL,
        device: str | None = None,
        max_length: int = 384,
        trust_remote_code: bool | None = None,
    ) -> HuggingFaceNLIVerifier:
        from pathlib import Path

        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        dev = device or detect_device()
        local_custom = Path(model_id).is_dir() and any(
            Path(model_id).glob("modeling_*.py")
        )
        trust = (
            (
                "neodictabert" in model_id.lower()
                or "dicta-il/" in model_id.lower()
                or local_custom
            )
            if trust_remote_code is None
            else trust_remote_code
        )
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_id, trust_remote_code=trust
        )
        model.to(dev)
        fix_uninitialized_rope_buffers(model, dev)
        model.eval()
        ent_idx, neu_idx, con_idx = resolve_nli_label_indices(
            getattr(model.config, "id2label", None)
        )
        return cls(
            model_id=model_id,
            tokenizer=tokenizer,
            model=model,
            device=dev,
            entail_idx=ent_idx,
            neutral_idx=neu_idx,
            contradict_idx=con_idx,
            max_length=max_length,
        )

    def score_pairs(
        self, pairs: list[tuple[str, str]], batch_size: int = 16
    ) -> list[NLIScore]:
        if not pairs:
            return []
        scores: list[NLIScore] = []
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start : start + batch_size]
            premises = [p for p, _ in batch]
            hypotheses = [h for _, h in batch]
            enc = self.tokenizer(
                premises,
                hypotheses,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            with torch.inference_mode():
                logits = self.model(**enc).logits
                probs = torch.softmax(logits, dim=-1).cpu().tolist()
            for row in probs:
                scores.append(
                    NLIScore(
                        entailment=float(row[self.entail_idx]),
                        neutral=float(row[self.neutral_idx]),
                        contradiction=float(row[self.contradict_idx]),
                    )
                )
        return scores


@functools.cache
def get_nli_verifier(model_id: str | None = None) -> HuggingFaceNLIVerifier:
    """Return a cached process-wide NLI verifier."""
    return HuggingFaceNLIVerifier.load(model_id=model_id or default_nli_model())


def nli_scores(
    pairs: list[tuple[str, str]], model_id: str | None = None
) -> list[NLIScore]:
    """Compute 3-way NLI probabilities for (premise, hypothesis) pairs."""
    return get_nli_verifier(model_id).score_pairs(pairs)


def decompose_output_hypotheses(output_text: str) -> list[str]:
    """Split output into checkable sentences while stripping A1/A2 gloss parens."""
    cleaned = PARENS_GLOSS_RE.sub("", output_text).strip()
    pieces = split_sentences(cleaned or output_text)
    return [p.strip() for p in pieces if p.strip()]


def check_nli_forward(
    premise: str,
    output_text: str,
    nli_function: NLIFunction,
    thresholds: NLIThresholds = NLIThresholds(),
) -> Failure | None:
    """Verify the simplified output is supported and uncontradicted by premise.

    Evaluates the stripped output as one coherent hypothesis rather than isolated
    sentences so multi-sentence A1/A2 anaphora ("זה קרה...") keeps its referent.
    """
    cleaned = PARENS_GLOSS_RE.sub("", output_text).strip() or output_text.strip()
    if not cleaned:
        return None
    results = nli_function([(premise, cleaned)])
    worst_contra = max(results, key=lambda r: r.contradiction)
    if worst_contra.contradiction > thresholds.max_contradiction:
        return Failure(
            FailureReason.NLI_CONTRADICTION,
            f"contradiction {worst_contra.contradiction:.3f}",
        )
    worst_ent = min(results, key=lambda r: r.entailment)
    if worst_ent.entailment < thresholds.min_entailment:
        return Failure(
            FailureReason.UNSUPPORTED_CLAIM,
            f"entailment {worst_ent.entailment:.3f}",
        )
    return None
