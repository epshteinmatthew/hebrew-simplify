"""Run the local Hebrew simplification API server and web demo.

Usage:
    uv run python scripts/serve.py
    uv run python scripts/serve.py --host 127.0.0.1 --port 8000
    uv run python scripts/serve.py --gguf models/news_student/hebsimp-news-q4_k_m.gguf
"""

import argparse
import os
from pathlib import Path

from hebsimp.config import (
    CIRCUMLOCUTION_GGUF_DEFAULT_PATH,
    NEWS_GGUF_DEFAULT_PATH,
    SERVE_CACHE_PATH,
)
from hebsimp.device import set_seed
from hebsimp.server import (
    DEFAULT_SERVER_HOST,
    DEFAULT_SERVER_PORT,
    create_server,
    load_default_service,
)
from hebsimp.simplifier import GENERATOR_NAMES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=DEFAULT_SERVER_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_SERVER_PORT)
    parser.add_argument("--generator", choices=GENERATOR_NAMES, default="gguf")
    parser.add_argument("--gguf", type=Path, default=NEWS_GGUF_DEFAULT_PATH)
    parser.add_argument(
        "--circumlocution-gguf",
        type=Path,
        default=CIRCUMLOCUTION_GGUF_DEFAULT_PATH,
        help="7B GGUF model for 1-word circumlocution and Pass 2+ unpacking",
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
        "--online",
        action="store_true",
        help="allow Hugging Face Hub network checks if DictaBERT/LaBSE are not cached",
    )
    args = parser.parse_args()

    if not args.online:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
    set_seed()

    print(f"Loading models ({args.generator})...")
    service = load_default_service(
        gguf_path=args.gguf,
        circumlocution_gguf_path=args.circumlocution_gguf,
        generator_name=args.generator,
        cache_path=None if args.no_cache else args.cache_db,
    )
    circ_status = "ready (lazy)" if service.circumlocution_available else "not found"
    print(f"Circumlocution 7B model: {circ_status}")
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
