"""Global reproducibility controls."""

import os
import random

import numpy as np


def set_global_seed(seed: int, deterministic: bool = True, *, seed_torch: bool = False) -> None:
    """Seed Python and NumPy, optionally seeding Torch when a local model needs it."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if not seed_torch:
        return
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.use_deterministic_algorithms(True, warn_only=True)
            if hasattr(torch.backends, "cudnn"):
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
    except (ImportError, OSError, RuntimeError):
        pass
