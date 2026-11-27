"""Run the Hebrew simplification API server and web demo (local or prod GPU).

Usage:
    uv run python scripts/serve.py
    uv run python scripts/serve.py --host 0.0.0.0 --port 8000 --gpu-layers -1
    uv run python scripts/serve.py --llm-url http://127.0.0.1:8081/v1 --circ-url http://127.0.0.1:8082/v1
"""

import argparse
import os
import threading
from pathlib import Path

from hebsimp.config import (
    CIRCUMLOCUTION_GGUF_DEFAULT_PATH,
    NEWS_GGUF_DEFAULT_PATH,
    SERVE_CACHE_PATH,
)
from hebsimp.device import set_seed
from hebsimp.local_llm_generator import gpu_offload_supported, resolve_gpu_layers
from hebsimp.server import (
    DEFAULT_SERVER_HOST,
    DEFAULT_SERVER_PORT,
    create_server,
    load_default_service,
)
from hebsimp.simplifier import GENERATOR_NAMES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=os.environ.get("HOST", DEFAULT_SERVER_HOST))
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("PORT", str(DEFAULT_SERVER_PORT))),
    )
    parser.add_argument("--generator", choices=GENERATOR_NAMES, default="gguf")
    parser.add_argument("--gguf", type=Path, default=NEWS_GGUF_DEFAULT_PATH)
    parser.add_argument(
        "--circumlocution-gguf",
        type=Path,
        default=CIRCUMLOCUTION_GGUF_DEFAULT_PATH,
        help="7B GGUF model for 1-word circumlocution and Pass 2+ unpacking",
    )
    parser.add_argument(
        "--gpu-layers",
        type=int,
        default=None,
        help="llama.cpp GPU layers (-1=all, 0=CPU; default auto)",
    )
    parser.add_argument(
        "--n-ctx",
        type=int,
        default=1024,
        help="GGUF context size (smaller keeps KV cache faster)",
    )
    parser.add_argument(
        "--llm-url",
        default=os.environ.get("HEBSIMP_LLM_URL", ""),
        help="OpenAI-compatible v1 base URL for 1.7B student",
    )
    parser.add_argument(
        "--llm-model",
        default=os.environ.get("HEBSIMP_LLM_MODEL", "hebsimp-student"),
        help="Model name sent to --llm-url",
    )
    parser.add_argument(
        "--llm-api-key",
        default=os.environ.get("HEBSIMP_LLM_API_KEY", ""),
        help="Bearer key for --llm-url / --circ-url",
    )
    parser.add_argument(
        "--llm-levels",
        default=os.environ.get("HEBSIMP_LLM_LEVELS", ""),
        help="Comma-separated levels for --llm-url (default a1,a2,b1,b2)",
    )
    parser.add_argument(
        "--circ-url",
        default=os.environ.get("HEBSIMP_CIRC_URL", ""),
        help="Optional OpenAI-compatible v1 base URL for 7B circumlocution",
    )
    parser.add_argument(
        "--circ-model",
        default=os.environ.get("HEBSIMP_CIRC_MODEL", "dictalm2.0-instruct"),
        help="Model name sent to --circ-url",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("HEBSIMP_API_KEY", ""),
        help="Require Bearer / X-API-Key token on POST /simplify* endpoints",
    )
    parser.add_argument(
        "--cache-db",
        type=Path,
        default=SERVE_CACHE_PATH,
        help="SQLite file for caching simplified sentences across requests",
    )
    parser.add_argument(
        "--no-cache", action="store_true", help="disable persistent SQLite cache"
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="skip background preloading of DictaBERT + LaBSE on startup",
    )
    parser.add_argument(
        "--warmup-circumlocution",
        action="store_true",
        help="also preload the 7B circumlocution model at startup",
    )
    parser.add_argument(
        "--online",
        action="store_true",
        help="allow Hugging Face Hub network checks if DictaBERT/LaBSE are not cached",
    )
    args = parser.parse_args()

    if not args.online:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
    set_seed()

    levels_tuple = (
        tuple(s.strip().lower() for s in args.llm_levels.split(",") if s.strip())
        if args.llm_levels.strip()
        else None
    )
    print(
        f"Loading models ({'remote' if args.llm_url else args.generator}, "
        f"llama_gpu_offload={gpu_offload_supported()}, "
        f"n_gpu_layers={resolve_gpu_layers(args.gpu_layers)})..."
    )
    service = load_default_service(
        gguf_path=args.gguf,
        circumlocution_gguf_path=args.circumlocution_gguf,
        generator_name=args.generator,
        cache_path=None if args.no_cache else args.cache_db,
        n_gpu_layers=args.gpu_layers,
        n_ctx=args.n_ctx,
        llm_url=args.llm_url,
        llm_model=args.llm_model,
        llm_api_key=args.llm_api_key,
        llm_levels=levels_tuple,
        circ_url=args.circ_url,
        circ_model=args.circ_model,
        api_key=args.api_key,
    )
    circ_status = (
        f"remote ({args.circ_url})"
        if args.circ_url
        else ("ready (lazy)" if service.circumlocution_available else "not found")
    )
    print(f"Circumlocution 7B model: {circ_status}")
    if args.no_warmup:
        service.ready = True
    else:
        threading.Thread(
            target=service.warmup,
            kwargs={"load_circumlocution": args.warmup_circumlocution},
            daemon=True,
        ).start()
        print("Warming up DictaBERT + LaBSE in background...")

    httpd = create_server(service, host=args.host, port=args.port)
    print(f"Serving demo UI and /simplify API at http://{args.host}:{args.port}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
