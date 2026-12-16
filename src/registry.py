import json
import os
import random

from src.config import Config

cfg = Config()
REG_PATH = "models/registry.json"


def build_registry():
    names = set()
    for y in cfg.years:
        d = os.path.join(cfg.data_root, str(y))
        names |= {n for n in os.listdir(d) if os.path.isdir(os.path.join(d, n))}

    bad = [b for b in cfg.bad_classes if b in names]
    real = sorted(names - set(bad))
    random.Random(cfg.seed).shuffle(real)           # random split, not alphabetical

    k = len(real) - cfg.n_holdout
    train, hold = real[:k], real[k:]

    reg = dict(order=train + hold + bad,            # [train | holdout | bad]
               n_train=len(train), n_hold=len(hold), n_bad=len(bad))
    os.makedirs("models", exist_ok=True)
    with open(REG_PATH, "w") as f:
        json.dump(reg, f, indent=1)
    return reg


def get_registry():
    if os.path.exists(REG_PATH):
        with open(REG_PATH) as f:
            return json.load(f)
    return build_registry()