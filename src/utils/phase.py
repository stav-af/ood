from dataclasses import replace

from src.config import Config


PHASES = ("pretrain", "train")

# settings with a per-phase override, e.g. lr_pretrain and lr_train for lr
PER_PHASE = ("lr", "wd", "train_label_smoothing")


def for_phase(cfg: Config, phase):
    """cfg with the phase's overrides copied into the shared fields.

    Code inside a phase then just reads cfg.lr, cfg.wd and so on. Seeds are not
    touched: code asks for get_seed(cfg, "pretrain") or get_seed(cfg, "train").
    """
    overrides = {}
    for name in PER_PHASE:
        value = getattr(cfg, f"{name}_{phase}")
        if value is not None:
            overrides[name] = value

    return replace(cfg, **overrides)
