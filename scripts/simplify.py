"""Simplify Hebrew sentences with the hybrid simplifier.

Each sentence goes down the decision ladder: already simple -> the
generator's first candidate that passes the validator -> the fallback's
output if it passes -> the fallback's partial output -> unchanged. The path
taken is printed with the result.

Usage:
    uv run scripts/simplify.py --text "<sentence>" [--explain]
    uv run scripts/simplify.py --input sentences.txt --output out.jsonl
    uv run scripts/simplify.py --generator none --text "..."   # fallback only

--generator seq2seq (default) needs a trained model in models/best/;
local_llm downloads the DictaLM model (GPU needed, add --llm-4bit on a
small GPU); none uses the fallback alone and runs on CPU.
"""

from pathlib import Path

from hebsimp.cli import make_parser, print_mode
from hebsimp.device import set_seed
from hebsimp.jsonl_io import to_json_dict, write_jsonl_atomic
from hebsimp.simplifier import (
    GENERATOR_NAMES,
    SimplifyResult,
    build_generator,
    simplify_many,
)


def print_result(sentence: str, result: SimplifyResult, explain: bool) -> None:
    print(f"\nInput:  {sentence}")
    print(f"Output: {result.text}")
    print(f"Path:   {result.path.value}")
    if result.remaining_hard_words:
        print(f"Hard words left: {', '.join(result.remaining_hard_words)}")
    if not explain:
        return
    for change in result.changes:
        print(f"  replaced {change.old_word} -> {change.new_word}")
    for failure in result.failures:
        print(f"  rejected ({failure.origin}): {failure.text}")
        print(f"    because: {', '.join(failure.reasons)}")


def read_sentences(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip()]


def main() -> None:
    parser = make_parser(__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="one sentence to simplify")
    source.add_argument("--input", type=Path, help="a file with one sentence per line")
    parser.add_argument("--output", type=Path, help="JSONL file for --input results")
    parser.add_argument(
        "--generator", choices=GENERATOR_NAMES, default="seq2seq", help="see above"
    )
    parser.add_argument("--model-dir", type=Path, help="trained model (default best)")
    parser.add_argument(
        "--llm-4bit", action="store_true", help="load the LLM in 4 bits"
    )
    parser.add_argument(
        "--explain", action="store_true", help="also print rejected candidates"
    )
    parser.add_argument("--force", action="store_true", help="overwrite --output")
    args = parser.parse_args()
    print_mode()
    set_seed()

    sentences = [args.text] if args.text else read_sentences(args.input)
    generator = build_generator(args.generator, args.model_dir, args.llm_4bit)
    results = simplify_many(sentences, generator)
    if args.output:
        records = []
        for sentence, result in zip(sentences, results, strict=True):
            records.append({"input": sentence, **to_json_dict(result)})
        write_jsonl_atomic(args.output, records, args.force)
        print(f"Wrote {len(records):,} results to {args.output}")
    if args.text or not args.output:
        for sentence, result in zip(sentences, results, strict=True):
            print_result(sentence, result, args.explain)


if __name__ == "__main__":
    main()
