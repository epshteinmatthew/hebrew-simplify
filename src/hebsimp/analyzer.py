"""Wrapper around the DictaBERT Hebrew analyzer (dicta-il/dictabert-joint).

This is the only module that knows the shape of the model's raw output. The
rest of the code works with the Token and AnalyzedSentence records built
here. The raw shape is documented by docs/analyzer_raw_example.json.

Example (one word of the raw output, abbreviated):
    {"token": <word>, "lex": <lemma>, "seg": [<prefix>, <stem>],
     "morph": {"pos": "NOUN", "feats": {"Gender": "Fem"}, "prefixes": ["ADP"]}}
becomes
    Token(surface=<word>, lemma=<lemma>, pos="NOUN", is_proper_noun=False,
          features={"Gender": "Fem"})

See docs/GLOSSARY.md for lemma, prefix and part of speech.
"""

import functools
from dataclasses import dataclass
from typing import Any

import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from hebsimp.config import (
    ANALYZER_BATCH_SIZE,
    ANALYZER_BLANK_LEMMA,
    ANALYZER_MODEL,
    ANALYZER_REVISION,
)
from hebsimp.records import AnalyzedSentence, Token
from hebsimp.runtime import detect_device

PROPER_NOUN_TAG = "PROPN"


@dataclass(frozen=True)
class LoadedAnalyzer:
    """The tokenizer and model, loaded once and reused."""

    tokenizer: Any
    model: Any
    device: str


def load_analyzer(device: str) -> LoadedAnalyzer:
    """Load the pinned analyzer revision onto device, in evaluation mode."""
    # All heads are loaded, including syntax and named entities that the
    # pipeline does not use: switching them off was measured at about 3%
    # faster on CPU (2026-11-20), not worth the extra code paths.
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


@functools.cache
def get_shared_analyzer() -> LoadedAnalyzer:
    """Return the process-wide analyzer, loading it on first use."""
    return load_analyzer(detect_device())


def analyze_raw(analyzer: LoadedAnalyzer, sentences: list[str]) -> list[dict[str, Any]]:
    """Return the model's unmodified JSON-style output, one dict per sentence."""
    # The model's predict() does not turn off gradient tracking itself;
    # inference_mode makes it faster and use less memory.
    with torch.inference_mode():
        return analyzer.model.predict(
            sentences, analyzer.tokenizer, output_style="json"
        )


def clean_lemma(raw_lemma: str | None) -> str | None:
    """Return the lemma, or None when the model gave a placeholder or nothing."""
    if raw_lemma is None:
        return None
    lemma = raw_lemma.strip()
    if not lemma or lemma == ANALYZER_BLANK_LEMMA:
        return None
    return lemma


def token_from_raw(raw_token: dict[str, Any]) -> Token:
    """Build a Token from one entry of the raw output's "tokens" list."""
    morph = raw_token["morph"]
    return Token(
        surface=raw_token["token"],
        lemma=clean_lemma(raw_token.get("lex")),
        pos=morph["pos"],
        is_proper_noun=morph["pos"] == PROPER_NOUN_TAG,
        features=dict(morph["feats"]),
    )


def sentence_from_raw(raw_sentence: dict[str, Any]) -> AnalyzedSentence:
    """Build an AnalyzedSentence from one entry of the raw output."""
    tokens = []
    for raw_token in raw_sentence["tokens"]:
        tokens.append(token_from_raw(raw_token))
    return AnalyzedSentence(text=raw_sentence["text"], tokens=tokens)


def analyze(
    sentences: list[str],
    analyzer: LoadedAnalyzer | None = None,
    show_progress: bool = True,
) -> list[AnalyzedSentence]:
    """Analyze sentences in batches of ANALYZER_BATCH_SIZE, keeping their order."""
    if analyzer is None:
        analyzer = get_shared_analyzer()
    results = []
    batch_starts = range(0, len(sentences), ANALYZER_BATCH_SIZE)
    progress = tqdm(
        total=len(sentences),
        desc="Analyzing",
        unit="sent",
        disable=not show_progress,
    )
    for start in batch_starts:
        batch = sentences[start : start + ANALYZER_BATCH_SIZE]
        for raw_sentence in analyze_raw(analyzer, batch):
            results.append(sentence_from_raw(raw_sentence))
        progress.update(len(batch))
    progress.close()
    return results
