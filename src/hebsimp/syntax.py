"""Universal Dependencies (UD) syntactic complexity metrics from DictaBERT parses.

Reads the `dep_func` and `dep_head_idx` fields already populated by
`hebsimp.analyzer.analyze()` (via `dicta-il/dictabert-joint`). Multi-sentence
blocks are split at terminal punctuation before measuring per-sentence clause
count and dependency tree depth so cross-sentence `parataxis` links do not
inflate clause complexity.
"""

from __future__ import annotations

from dataclasses import dataclass

from hebsimp.hebrew_text import TERMINAL_PUNCTUATION
from hebsimp.records import AnalyzedSentence, Token

# Finite/non-infinitival subordinate clause relations in UD Hebrew.
SUBORDINATE_CLAUSE_DEPS = frozenset(
    {"acl:relcl", "acl", "advcl", "ccomp", "csubj", "csubj:pass"}
)
CONSTRUCT_CHAIN_DEPS = frozenset({"compound:smixut"})
PASSIVE_CLAUSE_DEPS = frozenset({"csubj:pass", "nsubj:pass"})


@dataclass(frozen=True)
class SyntaxMetrics:
    """Per-block and per-sentence UD syntactic complexity summary."""

    sentence_count: int
    subordinate_clauses: int
    max_subclauses_per_sent: int
    subclauses_per_sent: float
    smixut_count: int
    smixut_per_sent: float
    passive_clause_count: int
    max_tree_depth: int


def split_analyzed_sentences(
    analyzed: AnalyzedSentence,
) -> list[list[tuple[int, Token]]]:
    """Split analyzed.tokens into per-sentence [(orig_idx, Token), ...] spans."""
    sentences: list[list[tuple[int, Token]]] = []
    current: list[tuple[int, Token]] = []
    for idx, token in enumerate(analyzed.tokens):
        current.append((idx, token))
        if token.surface in TERMINAL_PUNCTUATION:
            sentences.append(current)
            current = []
    if current:
        sentences.append(current)
    return sentences


def _segment_tree_depth(segment: list[tuple[int, Token]]) -> int:
    """Return max dependency hop depth inside one sentence token segment."""
    if not segment:
        return 0
    local_indices = {orig_idx for orig_idx, _tok in segment}
    heads = {orig_idx: tok.dep_head_idx for orig_idx, tok in segment}
    # If DictaBERT attaches every token via dep_head_idx within the segment,
    # roots point to -1 or outside this segment (e.g. cross-sentence parataxis).
    max_depth = 1
    for orig_idx, _tok in segment:
        depth = 1
        seen = {orig_idx}
        cur = heads[orig_idx]
        while cur in local_indices and cur not in seen and depth <= len(segment):
            seen.add(cur)
            depth += 1
            cur = heads[cur]
        if depth > max_depth:
            max_depth = depth
    return max_depth


def measure_syntax(analyzed: AnalyzedSentence) -> SyntaxMetrics:
    """Compute UD subordinate clause, construct-chain, passive, and depth metrics."""
    segments = split_analyzed_sentences(analyzed)
    if not segments:
        return SyntaxMetrics(0, 0, 0, 0.0, 0, 0.0, 0, 0)

    total_sub = 0
    max_sub = 0
    total_smixut = 0
    total_passive = 0
    max_depth = 0

    for seg in segments:
        sub_in_seg = sum(
            1 for _idx, tok in seg if tok.dep_func in SUBORDINATE_CLAUSE_DEPS
        )
        total_sub += sub_in_seg
        if sub_in_seg > max_sub:
            max_sub = sub_in_seg
        total_smixut += sum(
            1 for _idx, tok in seg if tok.dep_func in CONSTRUCT_CHAIN_DEPS
        )
        total_passive += sum(
            1 for _idx, tok in seg if tok.dep_func in PASSIVE_CLAUSE_DEPS
        )
        seg_depth = _segment_tree_depth(seg)
        if seg_depth > max_depth:
            max_depth = seg_depth

    n_sents = len(segments)
    return SyntaxMetrics(
        sentence_count=n_sents,
        subordinate_clauses=total_sub,
        max_subclauses_per_sent=max_sub,
        subclauses_per_sent=total_sub / n_sents,
        smixut_count=total_smixut,
        smixut_per_sent=total_smixut / n_sents,
        passive_clause_count=total_passive,
        max_tree_depth=max_depth,
    )
