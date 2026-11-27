"""Track 2 Step 2: generate silver simplifications with an open-weight teacher.

Runs an open-weight Hebrew LLM (default dicta-il/DictaLM-3.0-Nemotron-12B-Instruct)
on Vast.ai GPU with context-aware prompting (<context>, <sentence>, <level>) and
checkpoints progress to data/news_raw_pairs.jsonl every batch so --resume works.

Usage:
    uv run python scripts/news_2_generate.py [--resume] [--4bit] [--batch-size 16]
    uv run python scripts/news_2_generate.py --rehearsal
"""

import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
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
from hebsimp.pair_filter import clean_output

TEACHER_MAX_NEW_TOKENS = 192


def extract_teacher_reply(raw: str) -> str:
    """Keep only the first clean rewrite before any stray tags or blank lines."""
    if "</think>" in raw:
        raw = raw.split("</think>", 1)[1]
    text = raw.split("</simple>")[0].split("<level>")[0].split("<sentence>")[0]
    text = re.sub(r"</?[a-zA-Z_]*>?$", "", text.strip())
    first_para = text.strip().splitlines()[0] if text.strip() else ""
    return clean_output(first_para)


def load_http_batcher(teacher_url: str, max_workers: int = 16):
    """Query a local OpenAI-compatible server (e.g. CUDA llama-server) in parallel."""
    endpoint = teacher_url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint = f"{endpoint}/chat/completions"

    def one(system_prompt: str, user_message: str) -> str:
        payload = json.dumps(
            {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
                "temperature": 0.0,
                "max_tokens": TEACHER_MAX_NEW_TOKENS,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        content = body["choices"][0]["message"]["content"] or ""
        return extract_teacher_reply(content)

    def generate_batch(system_prompt: str, user_messages: list[str]) -> list[str]:
        workers = max(1, min(max_workers, len(user_messages)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(lambda m: one(system_prompt, m), user_messages))

    return generate_batch


def load_teacher_batcher(model_name: str, revision: str | None, load_4bit: bool):
    if REHEARSAL:
        import re

        from hebsimp.fakes import fake_teacher_output

        def fake_batch(_sys: str, msgs: list[str]) -> list[str]:
            out = []
            for msg in msgs:
                match = re.search(r"<sentence>(.*?)</sentence>", msg, re.S)
                src = match.group(1) if match else msg
                out.append(fake_teacher_output(src))
            return out

        return fake_batch

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    options: dict = {"dtype": torch.bfloat16, "device_map": "auto"}
    if load_4bit:
        from transformers import BitsAndBytesConfig

        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16
        )
    rev_kwargs = {"revision": revision} if revision else {}
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, trust_remote_code=True, **rev_kwargs
    )
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        model_name, trust_remote_code=True, **rev_kwargs, **options
    )
    model.eval()

    def render_prompt(system_prompt: str, user_message: str) -> str:
        try:
            return tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
                add_generation_prompt=True,
                tokenize=False,
            )
        except Exception:
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": f"{system_prompt}\n\n{user_message}"}],
                add_generation_prompt=True,
                tokenize=False,
            )

    def generate_batch(system_prompt: str, user_messages: list[str]) -> list[str]:
        prompts = [render_prompt(system_prompt, msg) for msg in user_messages]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        prompt_len = inputs["input_ids"].shape[-1]
        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=TEACHER_MAX_NEW_TOKENS,
                pad_token_id=tokenizer.pad_token_id,
            )
        replies = []
        for row in outputs:
            text = tokenizer.decode(row[prompt_len:], skip_special_tokens=True)
            replies.append(extract_teacher_reply(text))
        return replies

    return generate_batch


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
