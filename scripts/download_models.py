"""Download the pre-trained hebrew-simplify models from Hugging Face.

By default this fetches:
1. Pass 1 1.7B student GGUF (`models/news_student/`) and Tier 1 NLI factuality
   verifier (`models/factuality_nli/`) from `epshteinmatthew/hebrew-simplify`.
2. Pass 2+ / 1-word circumlocution 7B GGUF (`models/circumlocution/`) from
   `dicta-il/dictalm2.0-instruct-GGUF`.
3. Validator base models (`dicta-il/dictabert-joint`, `dicta-il/dictabert`,
   `sentence-transformers/LaBSE`) into the local Hugging Face cache so
   `scripts/serve.py` and `scripts/simplify.py` can run offline immediately.

Usage:
    uv run python scripts/download_models.py
    uv run python scripts/download_models.py --minimal
    uv run python scripts/download_models.py --include-seq2seq
"""

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

from hebsimp.config import (
    ANALYZER_MODEL,
    ANALYZER_REVISION,
    CIRCUMLOCUTION_GGUF_FILENAME,
    CIRCUMLOCUTION_GGUF_REPO,
    HF_MODELS_REPO,
    MASKED_LM_MODEL,
    MASKED_LM_REVISION,
    MODELS_DIR,
    SIMILARITY_MODEL,
    SIMILARITY_REVISION,
)


def download_project_models(
    repo_id: str,
    models_dir: Path,
    include_nli: bool = True,
    include_seq2seq: bool = False,
    include_circumlocution: bool = True,
    warm_validator_cache: bool = True,
) -> None:
    """Download project models into models_dir and optionally warm the HF cache."""
    models_dir.mkdir(parents=True, exist_ok=True)

    allow_patterns = ["news_student/*"]
    if include_nli:
        allow_patterns.append("factuality_nli/*")
    if include_seq2seq:
        allow_patterns.append("best/*")

    print(f"Downloading {', '.join(allow_patterns)} from {repo_id} -> {models_dir} ...")
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(models_dir),
        allow_patterns=allow_patterns,
    )

    if include_circumlocution:
        circ_dir = models_dir / "circumlocution"
        circ_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"Downloading {CIRCUMLOCUTION_GGUF_FILENAME} from "
            f"{CIRCUMLOCUTION_GGUF_REPO} -> {circ_dir} ..."
        )
        hf_hub_download(
            repo_id=CIRCUMLOCUTION_GGUF_REPO,
            filename=CIRCUMLOCUTION_GGUF_FILENAME,
            local_dir=str(circ_dir),
        )

    if warm_validator_cache:
        validator_models = (
            (ANALYZER_MODEL, ANALYZER_REVISION),
            (MASKED_LM_MODEL, MASKED_LM_REVISION),
            (SIMILARITY_MODEL, SIMILARITY_REVISION),
        )
        for model_id, revision in validator_models:
            print(f"Caching validator model {model_id} ({revision[:8]}) ...")
            snapshot_download(repo_id=model_id, revision=revision)

    print("All requested models are ready.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo",
        default=HF_MODELS_REPO,
        help=f"Hugging Face repo ID (default: {HF_MODELS_REPO})",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=MODELS_DIR,
        help="Destination directory for local models (default: models/)",
    )
    parser.add_argument(
        "--minimal",
        action="store_true",
        help=(
            "Only download the 1.1 GB Pass 1 student GGUF and validator cache "
            "(skip 4.1 GB 7B circumlocution and 1.4 GB NLI verifier)"
        ),
    )
    parser.add_argument(
        "--include-seq2seq",
        action="store_true",
        help=(
            "Also download models/best/ (2.2 GB mT5-base seq2seq model for "
            "--generator seq2seq)"
        ),
    )
    parser.add_argument(
        "--skip-validator-cache",
        action="store_true",
        help="Skip pre-caching DictaBERT and LaBSE in the Hugging Face cache",
    )
    args = parser.parse_args()

    download_project_models(
        repo_id=args.repo,
        models_dir=args.models_dir,
        include_nli=not args.minimal,
        include_seq2seq=args.include_seq2seq,
        include_circumlocution=not args.minimal,
        warm_validator_cache=not args.skip_validator_cache,
    )


if __name__ == "__main__":
    main()
