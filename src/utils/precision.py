import torch

from src.config import PhaseConfig


DTYPES = {
    "fp32": None,  # no autocast
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
}

PRECISIONS = ("auto", *DTYPES)


def resolve_precision(block: PhaseConfig, device):
    """Return (precision name, gradient scaling on/off) for one phase's block.

    "auto" means fp16 on CUDA and fp32 elsewhere. Unless set explicitly,
    gradient scaling is on only for fp16.
    """
    name = block.precision

    if name == "auto":
        name = "fp16" if device == "cuda" else "fp32"

    scaling = block.gradient_scaling
    if scaling is None:
        scaling = name == "fp16"

    return name, scaling


def autocast(device, name):
    dtype = DTYPES[name]
    return torch.amp.autocast(device, dtype=dtype, enabled=dtype is not None)
