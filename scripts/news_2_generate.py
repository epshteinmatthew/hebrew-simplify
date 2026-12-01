"""Track 2 Step 2: generate silver simplifications with an open-weight teacher.

Runs an open-weight Hebrew LLM (default dicta-il/DictaLM-3.0-Nemotron-12B-Instruct)
on Vast.ai GPU with context-aware prompting (<context>, <sentence>, <level>) and
checkpoints progress to data/news_raw_pairs.jsonl every batch so --resume works.

Usage:
    uv run python scripts/news_2_generate.py [--resume] [--4bit] [--batch-size 16]
    uv run python scripts/news_2_generate.py --rehearsal
"""

import re
from pathlib import Path

from tqdm import tqdm

from hebsimp.cli import make_parser, print_mode
from hebsimp.config import (
    LOCAL_LLM_MODEL,
    LOCAL_LLM_REVISION,
    NEWS_RAW_PAIRS_PATH,
    NEWS_SOURCES_PATH,
    NEWS_TRAINING_LEVELS,
    REHEARSAL,
)
from hebsimp.jsonl_io import append_jsonl_many, read_jsonl
from hebsimp.news_pipeline import build_teacher_user_message, load_news_system_prompt
from hebsimp.teacher import load_http_batcher, load_local_teacher_batcher


def load_teacher_batcher(model_name: str, revision: str | None, load_4bit: bool):
    if REHEARSAL:
        from hebsimp.fakes import fake_teacher_output

        def fake_batch(_sys: str, msgs: list[str]) -> list[str]:
            out = []
            for msg in msgs:
                match = re.search(r"<sentence>(.*?)</sentence>", msg, re.S)
                src = match.group(1) if match else msg
                out.append(fake_teacher_output(src))
            return out

        return fake_batch

    return load_local_teacher_batcher(model_name, revision, load_4bit)


def done_keys(path: Path) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    return {(row["id"], row["level"]) for row in read_jsonl(path)}


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument("--sources", type=Path, default=NEWS_SOURCES_PATH)
    parser.add_argument("--output", type=Path, default=NEWS_RAW_PAIRS_PATH)
    parser.add_argument("--teacher-model", default=LOCAL_LLM_MODEL)
    parser.add_argument("--teacher-revision", default=LOCAL_LLM_REVISION)
    parser.add_argument(
        "--teacher-url",
        help="OpenAI-compatible base/completions URL (e.g. http://127.0.0.1:18080/v1)",
    )
    parser.add_argument("--4bit", dest="load_4bit", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8 if REHEARSAL else 16)
    parser.add_argument("--levels", nargs="+", default=list(NEWS_TRAINING_LEVELS))
    parser.add_argument("--domains", nargs="+", default=["news", "wiki"])
    parser.add_argument("--limit", type=int, help="max source rows to process")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    print_mode()

    if args.output.exists() and not args.resume and not args.force:
        raise SystemExit(
            f"{args.output} already exists. Pass --resume to continue "
            "or --force to restart."
        )
    if args.force and args.output.exists() and not args.resume:
        args.output.unlink()

    allowed_domains = set(args.domains)
    sources = [
        row
        for row in read_jsonl(args.sources)
        if row.get("domain", "news") in allowed_domains
    ]
    # Prioritize political/news sentences before Wikipedia if capped by --limit.
    sources.sort(key=lambda r: 0 if r.get("domain", "news") == "news" else 1)
    if args.limit:
        sources = sources[: args.limit]
    already_done = done_keys(args.output) if args.resume else set()
    pending = [
        (row, level)
        for row in sources
        for level in args.levels
        if (row["id"], level) not in already_done
    ]
    print(f"Pending requests: {len(pending):,} ({len(already_done):,} already saved)")
    if not pending:
        return

    revision = args.teacher_revision if args.teacher_model == LOCAL_LLM_MODEL else None
    system_prompt = load_news_system_prompt()
    generate_batch = (
        load_http_batcher(args.teacher_url, max_workers=args.batch_size)
        if args.teacher_url
        else load_teacher_batcher(args.teacher_model, revision, args.load_4bit)
    )

    for start in tqdm(range(0, len(pending), args.batch_size), desc="Generating"):
        chunk = pending[start : start + args.batch_size]
        messages = [
            build_teacher_user_message(
                row["source"], row.get("prev_context", ""), level=level
            )
            for row, level in chunk
        ]
        outputs = generate_batch(system_prompt, messages)
        records = [
            {
                "id": row["id"],
                "article_id": row["article_id"],
                "split": row["split"],
                "domain": row.get("domain", "news"),
                "level": level,
                "source": row["source"],
                "output": output,
            }
            for (row, level), output in zip(chunk, outputs, strict=True)
        ]
        append_jsonl_many(args.output, records)
    print(f"Saved raw pairs to {args.output}")


if __name__ == "__main__":
    main()
