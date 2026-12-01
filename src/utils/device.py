import torch

from src.config import Config


DEVICES = ("auto", "cuda", "mps", "cpu")


def get_device(cfg: Config):
    """Return "cuda", "mps" or "cpu".

    "auto" picks the first one available, in that order. Asking for a device
    that isn't available is an error, never a silent fall back to the CPU.
    """
    available = {
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
        "cpu": True,
    }

    if cfg.device == "auto":
        return next(name for name, ok in available.items() if ok)

    if cfg.device not in available:
        raise ValueError(f"Unknown device {cfg.device!r}; choose from {DEVICES}")

    if not available[cfg.device]:
        raise RuntimeError(f"Device {cfg.device!r} is not available on this machine")

    return cfg.device
