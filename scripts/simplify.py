"""Simplify Hebrew sentences or articles with the multi-rung hybrid simplifier.

Each sentence goes down the decision ladder: already simple -> the simplest
generator candidate passing the active validation profile (or cascading across
--rungs: beginner -> intermediate -> light) -> safe fallback word swaps ->
partial fallback -> unchanged (+ remaining hard words).

Usage:
    uv run python scripts/simplify.py --text "<sentence or paragraph>" [--explain]
    uv run python scripts/simplify.py --level intermediate --text "<text>"
    uv run python scripts/simplify.py --input article.txt --output out.jsonl
    uv run python scripts/simplify.py --generator none --text "..."   # fallback only
"""

from pathlib import Path

from hebsimp.cli import make_parser, print_mode
from hebsimp.config import RUNG_NAMES
from hebsimp.device import set_seed
from hebsimp.hebrew_text import split_sentences
from hebsimp.jsonl_io import to_json_dict, write_jsonl_atomic
from hebsimp.simplifier import (
    GENERATOR_NAMES,
    SimplifyResult,
    build_generator,
    simplify_many,
)
from hebsimp.validator import cascade_profiles, profile_by_name


def print_result(sentence: str, result: SimplifyResult, explain: bool) -> None:
    path_label = (
        f"{result.path.value} ({result.rung})" if result.rung else result.path.value
    )
    print(f"\nInput:  {sentence}")
    print(f"Output: {result.text}")
    print(f"Path:   {path_label}")
    if result.remaining_hard_words:
        print(f"Hard words left: {', '.join(result.remaining_hard_words)}")
    if not explain:
        return
    for change in result.changes:
        print(f"  replaced {change.old_word} -> {change.new_word}")
    for failure in result.failures:
        print(f"  rejected ({failure.origin}): {failure.text}")
        print(f"    because: {', '.join(failure.reasons)}")


def read_paragraphs(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip()]


def split_paragraphs(
    paragraphs: list[str], no_split: bool
) -> tuple[list[str], list[int]]:
    """Flatten paragraphs into sentences and return sentence counts per paragraph."""
    flat: list[str] = []
    counts: list[int] = []
    for paragraph in paragraphs:
        pieces = (
            [paragraph] if no_split else (split_sentences(paragraph) or [paragraph])
        )
        flat.extend(pieces)
        counts.append(len(pieces))
    return flat, counts


def main() -> None:
    parser = make_parser(__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="a Hebrew sentence or paragraph to simplify")
    source.add_argument("--input", type=Path, help="file with one paragraph per line")
    parser.add_argument("--output", type=Path, help="JSONL file for --input results")
    parser.add_argument(
        "--generator", choices=GENERATOR_NAMES, default="seq2seq", help="see above"
    )
    parser.add_argument("--model-dir", type=Path, help="trained model (default best)")
    parser.add_argument(
        "--gguf", type=Path, help="path to local .gguf model (with --generator gguf)"
    )
    parser.add_argument(
        "--llm-4bit", action="store_true", help="load the LLM in 4 bits"
    )
    parser.add_argument(
        "--level",
        choices=RUNG_NAMES,
        help="validate against a single rung instead of cascading --rungs",
    )
    parser.add_argument(
        "--rungs",
        action="store_true",
        help="cascade beginner -> intermediate -> light (default without --level)",
    )
    parser.add_argument(
        "--always-simplify",
        action="store_true",
        help="skip the ALREADY_SIMPLE check",
    )
    parser.add_argument(
        "--no-split",
        action="store_true",
        help="do not split multi-sentence input into individual sentences first",
    )
    parser.add_argument(
        "--partial",
        action="store_true",
        help="allow unvalidated partial fallback word swaps when all rungs fail",
    )
    parser.add_argument(
        "--explain", action="store_true", help="also print rejected candidates"
    )
    parser.add_argument("--force", action="store_true", help="overwrite --output")
    args = parser.parse_args()
    print_mode()
    set_seed()

    profile = profile_by_name(args.level) if args.level else None
    rungs = None if args.level else cascade_profiles()
    paragraphs = [args.text.strip()] if args.text else read_paragraphs(args.input)
    sentences, counts = split_paragraphs(paragraphs, args.no_split)

    generator = build_generator(
        args.generator, args.model_dir, args.llm_4bit, gguf_path=args.gguf
    )
    results = simplify_many(
        sentences,
        generator,
        profile=profile,
        rungs=rungs,
        always_simplify=args.always_simplify,
        allow_partial=args.partial or args.level == "strict",
    )
    if args.output:
        records = []
        for sentence, result in zip(sentences, results, strict=True):
            records.append({"input": sentence, **to_json_dict(result)})
        write_jsonl_atomic(args.output, records, args.force)
        print(f"Wrote {len(records):,} results to {args.output}")
    if args.text or not args.output:
        offset = 0
        for count in counts:
            group_sentences = sentences[offset : offset + count]
            group_results = results[offset : offset + count]
            offset += count
            for sentence, result in zip(group_sentences, group_results, strict=True):
                print_result(sentence, result, args.explain)
            if count > 1:
                combined = " ".join(r.text for r in group_results)
                print(f"\nCombined:\n{combined}")


if __name__ == "__main__":
    main()
