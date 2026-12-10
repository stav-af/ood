import random

import numpy as np
import torch


def seed_everything(seed):
    """Seed the global Python, NumPy and PyTorch (all devices) generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_generator(seed):
    return torch.Generator().manual_seed(seed)
