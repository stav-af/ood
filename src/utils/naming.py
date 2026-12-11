"""Where a run's files go. Nothing here reads or writes files.

runs/<dataset>/<model>/
  pretrain-e12-s42/              a pretrain run (see pretrain_run_dir)
    config.json
    history.jsonl
    checkpoints/epoch_012.pth
    imagenet0.2-d0-t42/          a train run started from that pretrain (see run_dir)
      config.json
      history.jsonl
      checkpoints/epoch_000.pth  copy of the pretrain checkpoint it started from
                  epoch_001.pth ...
      results/n100-t0.5-r0/      one folder per set of measure settings (see results_dir)
        measure.json
        per_class_epoch_000.csv ...  one per measured checkpoint
        per_image_epoch_000.csv ...  one row per measured image
    imagenet0.5-d0-t42/          another train run from the same pretrain
    none-d0-t42/                 the control arm (--junk none): no junk
      results/n100-t0.5-r0-imagenet0.2/  measured on another junk mix (--junk-measure)
"""
import re
from pathlib import Path

from src.config import Config


def model_runs_dir(cfg: Config):
    return Path(cfg.runs_dir) / cfg.dataset / cfg.model


def _seed_part(seeds):
    """{"d": 0, "t": 42} -> "d0-t42", or "s3" when every seed is the same."""
    values = set(seeds.values())
    if len(values) == 1:
        return f"s{values.pop()}"
    return "-".join(f"{prefix}{seed}" for prefix, seed in seeds.items())


def default_pretrain_name(cfg: Config):
    # pretraining never sees junk, so the junk settings are not in the name
    return f"pretrain-e{cfg.pretrain.epochs}-s{cfg.pretrain.seed}"


def default_run_name(cfg: Config):
    return f"{_mix_name(cfg.junk, cfg)}-{_seed_part({'d': cfg.data_seed, 't': cfg.train.seed})}"


def _mix_name(junk, cfg: Config):
    """The junk source and fraction, e.g. imagenet0.2; "none" has no fraction."""
    if junk == "none":
        return "none"
    # :g prints 0.2 as "0.2" and 0.25 as "0.25", not "0.200000"
    return f"{junk}{cfg.ood_mix:g}"


def pretrain_run_dir(cfg: Config):
    """The pretrain run: written by pretrain, read by train."""
    if cfg.init_from is not None:
        return Path(cfg.init_from)
    return model_runs_dir(cfg) / default_pretrain_name(cfg)


def run_dir(cfg: Config):
    """The train run, inside the pretrain run it starts from.

    Written by train, read by measure.
    """
    return pretrain_run_dir(cfg) / (cfg.run_name or default_run_name(cfg))


def checkpoint_path(run, epoch):
    # zero-padded so the files sort in epoch order
    return Path(run) / "checkpoints" / f"epoch_{epoch:03d}.pth"


def list_checkpoints(run):
    """[(epoch, path), ...] for the run's saved checkpoints, in epoch order."""
    found = []
    for path in (Path(run) / "checkpoints").glob("epoch_*.pth"):
        match = re.fullmatch(r"epoch_(\d+)\.pth", path.name)
        if match:
            found.append((int(match.group(1)), path))
    return sorted(found)


def latest_checkpoint(run):
    checkpoints = list_checkpoints(run)
    if not checkpoints:
        raise FileNotFoundError(
            f"no checkpoints in {Path(run) / 'checkpoints'}. "
            "Run pretrain first, or pass --init-from with an existing pretrain run"
        )
    return checkpoints[-1][1]


def default_results_name(cfg: Config):
    name = f"n{cfg.test_size}-t{cfg.rex_threshold:g}-r{cfg.rex_seed}"
    # every compared measure setting must change the name, or a new value would
    # hit the results guard instead of getting its own folder. The mask value is
    # left out at its default (0), so those names stay as they were.
    if cfg.rex_mask_value != 0:
        name += f"-m{cfg.rex_mask_value:g}"
    # measured on another junk mix than the run trained on (--junk-measure)
    if cfg.junk_measure != cfg.junk:
        name += f"-{_mix_name(cfg.junk_measure, cfg)}"
    return name


def results_dir(cfg: Config, run):
    """The results of one set of measure settings, inside the train run."""
    return Path(run) / "results" / (cfg.results_name or default_results_name(cfg))


def resume_path(run):
    """Everything needed to carry on training after the last finished epoch (see resume.py)."""
    return Path(run) / "resume.pt"


def metrics_path(run):
    """One JSON line per training epoch: losses, accuracies and learning rate."""
    return Path(run) / "metrics.jsonl"


def run_of_results(results):
    """The train run a results folder belongs to: <run>/results/<name>."""
    return Path(results).parent.parent


def results_path(results, epoch):
    return Path(results) / f"per_class_epoch_{epoch:03d}.csv"


def per_image_path(results, epoch):
    return Path(results) / f"per_image_epoch_{epoch:03d}.csv"
