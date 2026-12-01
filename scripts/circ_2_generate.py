"""Track 3 Step 2: generate C1, unpack, and A1-C1 word circumlocution pairs on GPU.

Supports either an OpenAI-compatible GPU server (--teacher-url, e.g. llama-server
serving Gemma-3-27B-it) or direct HuggingFace Transformers loading (--teacher-model).
Supports --resume cleanly per source id.

Usage:
    uv run python scripts/circ_2_generate.py --task all --teacher-url URL --resume
    uv run python scripts/circ_2_generate.py --task word --4bit --resume
    uv run python scripts/circ_2_generate.py --rehearsal --force
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from tqdm import tqdm

from hebsimp.circ_pipeline import (
    build_circ_unpack_teacher_message,
    build_circ_word_teacher_message,
    parse_circ_unpack_json,
    parse_circ_word_json,
)
from hebsimp.cli import make_parser, print_mode
from hebsimp.config import (
    CIRC_UNPACK_RAW_PAIRS_PATH,
    CIRC_UNPACK_SOURCES_PATH,
    CIRC_WORD_RAW_PAIRS_PATH,
    CIRC_WORD_SOURCES_PATH,
    LOCAL_LLM_MODEL,
    LOCAL_LLM_REVISION,
    NEWS_C1_RAW_PAIRS_PATH,
    NEWS_C1_SOURCES_PATH,
    PROMPTS_DIR,
    REHEARSAL,
)
from hebsimp.jsonl_io import append_jsonl_many, read_jsonl
from hebsimp.news_pipeline import build_teacher_user_message, load_news_system_prompt
from hebsimp.teacher import (
    extract_teacher_reply,
    load_http_batcher,
    load_local_teacher_batcher,
)

CIRC_WORD_SYSTEM_PATH = PROMPTS_DIR / "circ_word_system.md"
CIRC_UNPACK_SYSTEM_PATH = PROMPTS_DIR / "circ_unpack_system.md"
WORD_MAX_NEW_TOKENS = 520
UNPACK_MAX_NEW_TOKENS = 1200


def _done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {str(row["id"]) for row in read_jsonl(path)}


def _load_batcher(args, *, max_tokens: int, json_mode: bool):
    postprocess = (lambda s: s.strip()) if json_mode else extract_teacher_reply
    if REHEARSAL:
        if not json_mode:

            def fake_c1(_sys: str, msgs: list[str]) -> list[str]:
                out = []
                for msg in msgs:
                    m = re.search(r"<sentence>(.*?)</sentence>", msg, re.S)
                    src = (m.group(1) if m else msg).strip()
                    out.append(f"{src.rstrip('.')} בבירור.")
                return out

            return fake_c1

        def fake_json(_sys: str, msgs: list[str]) -> list[str]:
            out = []
            for msg in msgs:
                lv_m = re.search(r"<levels>(.*?)</levels>", msg, re.S)
                levels = [
                    x.strip() for x in (lv_m.group(1) if lv_m else "a1,a2").split(",")
                ]
                if "<target>" in msg:
                    payload = {
                        lv: {"replace": "דבר פשוט", "gloss": "הסבר קל למתחילים"}
                        for lv in levels
                    }
                else:
                    src_m = re.search(r"<sentence>(.*?)</sentence>", msg, re.S)
                    src = src_m.group(1).strip() if src_m else "משפט פשוט."
                    payload = {lv: f"{src} ({lv})" for lv in levels}
                out.append(json.dumps(payload, ensure_ascii=False))
            return out

        return fake_json

    if args.teacher_url:
        return load_http_batcher(
            args.teacher_url,
            max_workers=args.batch_size,
            max_tokens=max_tokens,
            postprocess=postprocess,
        )
    revision = args.teacher_revision if args.teacher_model == LOCAL_LLM_MODEL else None
    return load_local_teacher_batcher(
        args.teacher_model,
        revision,
        args.load_4bit,
        max_tokens=max_tokens,
        postprocess=postprocess,
    )


def _run_c1(args, batcher) -> None:
    if not args.c1_sources.exists():
        print(f"Skipping c1: {args.c1_sources} missing")
        return
    if args.force and args.c1_out.exists() and not args.resume:
        args.c1_out.unlink()
    done = _done_ids(args.c1_out) if args.resume else set()
    rows = [r for r in read_jsonl(args.c1_sources) if str(r["id"]) not in done]
    if args.limit:
        rows = rows[: args.limit]
    print(f"[c1] Pending: {len(rows):,} ({len(done):,} done)")
    if not rows:
        return
    sys_prompt = load_news_system_prompt()
    for start in tqdm(range(0, len(rows), args.batch_size), desc="c1"):
        chunk = rows[start : start + args.batch_size]
        msgs = [
            build_teacher_user_message(
                r["source"], r.get("prev_context", ""), level="c1"
            )
            for r in chunk
        ]
        outputs = batcher(sys_prompt, msgs)
        records = [
            {
                "id": r["id"],
                "article_id": r["article_id"],
                "split": r["split"],
                "domain": r.get("domain", "news"),
                "level": "c1",
                "source": r["source"],
                "prev_context": r.get("prev_context", ""),
                "output": out,
            }
            for r, out in zip(chunk, outputs, strict=True)
        ]
        append_jsonl_many(args.c1_out, records)


def _run_unpack(args, batcher) -> None:
    if not args.unpack_sources.exists():
        print(f"Skipping unpack: {args.unpack_sources} missing")
        return
    if args.force and args.unpack_out.exists() and not args.resume:
        args.unpack_out.unlink()
    done = _done_ids(args.unpack_out) if args.resume else set()
    rows = [r for r in read_jsonl(args.unpack_sources) if str(r["id"]) not in done]
    if args.limit:
        rows = rows[: args.limit]
    print(f"[unpack] Pending: {len(rows):,} ({len(done):,} done)")
    if not rows:
        return
    sys_prompt = CIRC_UNPACK_SYSTEM_PATH.read_text(encoding="utf-8").strip()
    levels = ("a1", "a2", "b1", "b2", "c1")
    for start in tqdm(range(0, len(rows), args.batch_size), desc="unpack"):
        chunk = rows[start : start + args.batch_size]
        msgs = [build_circ_unpack_teacher_message(r) for r in chunk]
        raws = batcher(sys_prompt, msgs)
        records = [
            {
                "id": r["id"],
                "article_id": r["article_id"],
                "split": r["split"],
                "domain": r.get("domain", "news"),
                "source": r["source"],
                "prev_context": r.get("prev_context", ""),
                "raw_output": raw,
                "parsed": parse_circ_unpack_json(raw, levels),
            }
            for r, raw in zip(chunk, raws, strict=True)
        ]
        append_jsonl_many(args.unpack_out, records)


def _run_word(args, batcher) -> None:
    if not args.word_sources.exists():
        print(f"Skipping word: {args.word_sources} missing")
        return
    if args.force and args.word_out.exists() and not args.resume:
        args.word_out.unlink()
    done = _done_ids(args.word_out) if args.resume else set()
    rows = [r for r in read_jsonl(args.word_sources) if str(r["id"]) not in done]
    if args.limit:
        rows = rows[: args.limit]
    print(f"[word] Pending: {len(rows):,} ({len(done):,} done)")
    if not rows:
        return
    sys_prompt = CIRC_WORD_SYSTEM_PATH.read_text(encoding="utf-8").strip()
    for start in tqdm(range(0, len(rows), args.batch_size), desc="word"):
        chunk = rows[start : start + args.batch_size]
        msgs = [build_circ_word_teacher_message(r) for r in chunk]
        raws = batcher(sys_prompt, msgs)
        records = [
            {
                **r,
                "raw_output": raw,
                "parsed": {
                    lv: {"replace": rep, "gloss": gl}
                    for lv, (rep, gl) in parse_circ_word_json(raw, r["levels"]).items()
                },
            }
            for r, raw in zip(chunk, raws, strict=True)
        ]
        append_jsonl_many(args.word_out, records)


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument(
        "--task", choices=("all", "c1", "unpack", "word"), default="all"
    )
    parser.add_argument("--c1-sources", type=Path, default=NEWS_C1_SOURCES_PATH)
    parser.add_argument("--c1-out", type=Path, default=NEWS_C1_RAW_PAIRS_PATH)
    parser.add_argument("--unpack-sources", type=Path, default=CIRC_UNPACK_SOURCES_PATH)
    parser.add_argument("--unpack-out", type=Path, default=CIRC_UNPACK_RAW_PAIRS_PATH)
    parser.add_argument("--word-sources", type=Path, default=CIRC_WORD_SOURCES_PATH)
    parser.add_argument("--word-out", type=Path, default=CIRC_WORD_RAW_PAIRS_PATH)
    parser.add_argument("--teacher-model", default=LOCAL_LLM_MODEL)
    parser.add_argument("--teacher-revision", default=LOCAL_LLM_REVISION)
    parser.add_argument("--teacher-url", help="OpenAI-compatible v1 server URL")
    parser.add_argument("--4bit", dest="load_4bit", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8 if REHEARSAL else 16)
    parser.add_argument("--limit", type=int, help="optional cap per task")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    print_mode()

    if args.task in ("all", "c1"):
        _run_c1(args, _load_batcher(args, max_tokens=192, json_mode=False))
    if args.task in ("all", "unpack"):
        _run_unpack(
            args, _load_batcher(args, max_tokens=UNPACK_MAX_NEW_TOKENS, json_mode=True)
        )
    if args.task in ("all", "word"):
        _run_word(
            args, _load_batcher(args, max_tokens=WORD_MAX_NEW_TOKENS, json_mode=True)
        )


if __name__ == "__main__":
    main()
