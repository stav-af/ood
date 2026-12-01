from dataclasses import replace

from src.config import Config
from src.utils.seed import get_seed


PHASES = ("pretrain", "train")

# settings with a per-phase override, e.g. lr_pretrain and lr_train for lr
PER_PHASE = ("lr", "wd", "train_label_smoothing")


def for_phase(cfg: Config, phase):
    """cfg with the phase's overrides copied into the shared fields.

    Code inside a phase then just reads cfg.lr, cfg.wd and so on. In pretraining,
    cfg.train_seed becomes the pretrain seed, so the loaders and the model use it.
    """
    overrides = {}
    for name in PER_PHASE:
        value = getattr(cfg, f"{name}_{phase}")
        if value is not None:
            overrides[name] = value

    if phase == "pretrain":
        overrides["train_seed"] = get_seed(cfg, "pretrain")

    return replace(cfg, **overrides)
