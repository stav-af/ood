import random

import numpy as np
import torch

from src.config import Config


# data: which images are mixed, measured and sampled
# train: model initialisation, shuffling, augmentation, dropout
# rex: ReX's explanation search
DEFAULT_SEEDS = {"data": 0, "train": 42, "rex": 0}


def get_seed(cfg: Config, kind):
    """Return the "data", "train" or "rex" seed.

    The specific setting wins, then cfg.seed, then the default for that kind.
    """
    specific = {"data": cfg.data_seed, "train": cfg.train_seed, "rex": cfg.rex_seed}[kind]

    for value in (specific, cfg.seed):
        if value is not None:
            return value

    return DEFAULT_SEEDS[kind]


def seed_everything(seed):
    """Seed the global Python, NumPy and PyTorch (all devices) generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_generator(seed):
    return torch.Generator().manual_seed(seed)
