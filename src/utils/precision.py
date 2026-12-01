import torch

from src.config import Config


DTYPES = {
    "fp32": None,  # no autocast
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
}

PRECISIONS = ("auto", *DTYPES)


def resolve_precision(cfg: Config, phase, device):
    """Return (precision name, gradient scaling on/off) for "pretrain" or "train".

    The phase setting wins over cfg.precision. "auto" means fp16 on CUDA and
    fp32 elsewhere. Unless set explicitly, gradient scaling is on only for fp16.
    """
    by_phase = {"pretrain": cfg.precision_pretrain, "train": cfg.precision_train}
    name = by_phase[phase] or cfg.precision

    if name == "auto":
        name = "fp16" if device == "cuda" else "fp32"

    scaling = cfg.gradient_scaling
    if scaling is None:
        scaling = name == "fp16"

    return name, scaling


def autocast(device, name):
    dtype = DTYPES[name]
    return torch.amp.autocast(device, dtype=dtype, enabled=dtype is not None)
