from dataclasses import replace

from src.config import Config


PHASES = ("pretrain", "train")

# settings with a per-phase override, e.g. lr_pretrain and lr_train for lr
PER_PHASE = ("lr", "wd", "train_label_smoothing", "precision")

# A bigger refactor for later. Settings that differ by phase are still spread
# over three patterns: a shared field with _pretrain/_train overrides (the ones
# above, copied in by for_phase), and two separate fields with no shared value
# (pretrain_epochs/train_epochs, pretrain_seed/train_seed). If more per-phase
# settings appear (batch size, optimiser, ...), give each phase one block:
#
#     @dataclass(frozen=True)
#     class PhaseConfig:
#         epochs: int
#         seed: int | None
#         lr: float
#         wd: float
#         label_smoothing: float
#         precision: str
#
#     class Config:
#         pretrain: PhaseConfig
#         train: PhaseConfig
#
# Code would read cfg.train.lr, and for_phase would go. It touches most of the
# code: the setting() tags, build_config, the flag dest check and --dry-run
# all walk the flat fields(Config), and config.json's keys would change.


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
