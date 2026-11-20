"""Wrapper around the DictaBERT Hebrew analyzer (dicta-il/dictabert-joint).

This is the only module that knows the shape of the model's raw output; the
rest of the code will use the Token records built here (added in Step 1).
The raw shape is documented by docs/analyzer_raw_example.json.

Example (one word of the raw output, abbreviated):
    {"token": <word>, "lex": <lemma>, "seg": [<prefix>, <stem>],
     "morph": {"pos": "NOUN", "feats": {"Gender": "Fem"}, "prefixes": ["ADP"]}}

See docs/GLOSSARY.md for lemma, prefix and part of speech.
"""

from dataclasses import dataclass
from typing import Any

import torch
from transformers import AutoModel, AutoTokenizer

from hebsimp.config import ANALYZER_MODEL, ANALYZER_REVISION


@dataclass(frozen=True)
class LoadedAnalyzer:
    """The tokenizer and model, loaded once and reused."""

    tokenizer: Any
    model: Any
    device: str


def load_analyzer(device: str) -> LoadedAnalyzer:
    """Load the pinned analyzer revision onto device, in evaluation mode."""
    tokenizer = AutoTokenizer.from_pretrained(
        ANALYZER_MODEL, revision=ANALYZER_REVISION
    )
    # trust_remote_code runs the model's own Python file from the Hub; the
    # pinned revision fixes exactly which version of that file runs.
    model = AutoModel.from_pretrained(
        ANALYZER_MODEL,
        revision=ANALYZER_REVISION,
        trust_remote_code=True,
    )
    model.to(device)
    model.eval()
    return LoadedAnalyzer(tokenizer=tokenizer, model=model, device=device)


def analyze_raw(analyzer: LoadedAnalyzer, sentences: list[str]) -> list[dict[str, Any]]:
    """Return the model's unmodified JSON-style output, one dict per sentence."""
    # The model's predict() does not turn off gradient tracking itself;
    # inference_mode makes it faster and use less memory.
    with torch.inference_mode():
        return analyzer.model.predict(
            sentences, analyzer.tokenizer, output_style="json"
        )
