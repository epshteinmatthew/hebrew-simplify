"""GPU step 1: check the machine before spending GPU time. PASS or FAIL per line.

Checks the GPU (name, memory, bf16), that every data and prompt file is
there (with row counts), that each Hugging Face model can be downloaded
(naming any that need a login), whether the local LLM fits in GPU memory
(full precision, --llm-4bit, or not at all), and free disk space.

Usage:
    uv run python scripts/gpu_1_check.py
"""

import torch

from hebsimp import config
from hebsimp.cli import make_parser, print_mode
from hebsimp.handoff import archive_name, bundle_files, free_disk_gb

PINNED_MODELS = (
    ("ANALYZER_MODEL", "ANALYZER_REVISION"),
    ("SIMILARITY_MODEL", "SIMILARITY_REVISION"),
    ("MASKED_LM_MODEL", "MASKED_LM_REVISION"),
    ("SEQ2SEQ_MODEL_NAME", "SEQ2SEQ_MODEL_REVISION"),
    ("LOCAL_LLM_MODEL", "LOCAL_LLM_REVISION"),
)
BYTES_PER_GB = 1024**3


def line(passed: bool | None, text: str) -> bool:
    """Print one check; None means not applicable (shown as SKIP)."""
    label = {True: "PASS", False: "FAIL", None: "SKIP"}[passed]
    print(f"{label}  {text}")
    return passed is not False


def check_gpu() -> tuple[bool, float]:
    """Return (ok, GPU memory in GB)."""
    if not torch.cuda.is_available():
        ok = line(None if config.REHEARSAL else False, "no CUDA GPU found")
        return ok, 0.0
    properties = torch.cuda.get_device_properties(0)
    memory = properties.total_memory / BYTES_PER_GB
    line(True, f"GPU {properties.name}, {memory:.0f} GB")
    bf16 = torch.cuda.is_bf16_supported()
    line(True, f"bf16 {'supported' if bf16 else 'not supported: full precision'}")
    enough = memory >= config.TRAINING_GPU_MEMORY_GB
    line(enough, f"at least {config.TRAINING_GPU_MEMORY_GB} GB for training")
    return enough, memory


def count_rows(path) -> int:
    with path.open(encoding="utf-8-sig") as file:
        return sum(1 for text in file if text.strip())


def check_files() -> bool:
    try:
        files = bundle_files()
    except FileNotFoundError as error:
        return line(False, f"{error}. Unpack gpu_bundle.tar.gz here.")
    for path in files:
        line(True, f"{archive_name(path)}: {count_rows(path):,} lines")
    return True


def check_models() -> bool:
    from huggingface_hub import model_info
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

    ok = True
    for name_key, revision_key in PINNED_MODELS:
        name = getattr(config, name_key)
        try:
            info = model_info(name, revision=getattr(config, revision_key))
        except GatedRepoError:
            ok = line(False, f"{name}: needs a login (huggingface-cli login)") and ok
            continue
        except (RepositoryNotFoundError, OSError) as error:
            ok = line(False, f"{name}: cannot reach it ({type(error).__name__})") and ok
            continue
        gated = " (gated: accept its terms on the Hub)" if info.gated else ""
        line(True, f"{name} @ {info.sha[:10]} can be downloaded{gated}")
    return ok


def check_llm_fit(memory: float) -> None:
    if memory >= config.LOCAL_LLM_MEMORY_GB_FULL:
        line(True, "local LLM fits at full precision (bf16)")
    elif memory >= config.LOCAL_LLM_MEMORY_GB_4BIT:
        line(True, "local LLM needs --llm-4bit on this GPU")
    else:
        line(None, "local LLM does not fit; skip runbook step G7")


def check_disk() -> bool:
    needed = (
        config.MAX_EPOCHS * config.CHECKPOINT_GB
        + config.OPTIMIZER_STATE_GB
        + config.MODEL_DOWNLOADS_GB
    )
    free = free_disk_gb()
    # Rehearsal sizes are tiny, so there the full-size need is only reported.
    enough = None if config.REHEARSAL and free < needed else free >= needed
    ok = line(enough, f"{free:.0f} GB free disk; training needs about {needed:.0f} GB")
    with_llm = needed + config.LOCAL_LLM_DOWNLOAD_GB
    line(free >= with_llm or None, f"about {with_llm:.0f} GB with the local LLM (G7)")
    return ok


def main() -> None:
    parser = make_parser(__doc__)
    parser.parse_args()
    print_mode()
    gpu_ok, memory = check_gpu()
    results = [gpu_ok, check_files(), check_models(), check_disk()]
    check_llm_fit(memory)
    if all(results):
        print("\nAll required checks passed.")
    else:
        raise SystemExit("\nSome checks FAILED; fix them before training.")


if __name__ == "__main__":
    main()
