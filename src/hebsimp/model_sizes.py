"""How much disk each evaluated system's models take, for the comparison report.

Example:
    system_sizes(["copy", "seq2seq_hybrid"])
    ->  {"copy": "0 GB", "seq2seq_hybrid": "3.1 GB (models/best + fallback)"}
"""

from pathlib import Path

from hebsimp.config import (
    ANALYZER_MODEL,
    LOCAL_LLM_MODEL,
    MASKED_LM_MODEL,
    MODELS_DIR,
    SIMILARITY_MODEL,
)

BYTES_PER_GB = 1024**3
# The models every ladder system loads besides its generator.
LADDER_MODELS = (ANALYZER_MODEL, MASKED_LM_MODEL, SIMILARITY_MODEL)


def folder_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())


def hub_bytes(repo_ids: tuple[str, ...]) -> int:
    """Return the size of the given models in the Hugging Face cache."""
    from huggingface_hub import scan_cache_dir

    total = 0
    for repo in scan_cache_dir().repos:
        if repo.repo_id in repo_ids:
            total += repo.size_on_disk
    return total


def gigabytes(byte_count: int) -> str:
    return f"{byte_count / BYTES_PER_GB:.1f} GB"


def system_bytes(system: str) -> int:
    best = folder_bytes(MODELS_DIR / "best")
    ladder = hub_bytes(LADDER_MODELS)
    sizes = {
        "copy": 0,
        "teacher": 0,
        "fallback_only": ladder,
        "seq2seq_only": best,
        "seq2seq_hybrid": best + ladder,
        "llm_only": hub_bytes((LOCAL_LLM_MODEL,)),
        "llm_hybrid": hub_bytes((LOCAL_LLM_MODEL,)) + ladder,
    }
    return sizes[system]


def system_sizes(systems: list[str]) -> dict[str, str]:
    return {system: gigabytes(system_bytes(system)) for system in systems}
