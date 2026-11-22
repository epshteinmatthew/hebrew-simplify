"""Machine setup shared by every script: the compute device and the random seed.

Kept in one module so every script makes the same choice the same way.

Example:
    detect_device()  ->  "cpu"   (or "cuda", "mps")
    set_seed()       # seeds Python's random and torch with RANDOM_SEED
"""

import random

import torch

from hebsimp.config import RANDOM_SEED


def detect_device() -> str:
    """Return the best available torch device name: cuda, then mps, then cpu."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Seed every random number generator the pipeline uses."""
    random.seed(seed)
    torch.manual_seed(seed)
