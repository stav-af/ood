"""Writing a run's files: config.json, history.jsonl and checkpoints."""
import json
import os
import shutil
import socket
import subprocess
import sys
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

import torch

from src.config import Config
from src.utils.device import get_device
from src.utils.seed import get_seed


# not settings: they say where the run is, not what it does
# (seed is replaced by the three resolved seeds)
NOT_SETTINGS = {"runs_dir", "run_name", "init_from", "seed"}

# fields pretraining never reads, left out of a pretrain run's config.json
PRETRAIN_UNUSED = {
    "imagenet_root", "ood_mix", "ood_label", "epochs", "save_every",
    "precision_train", "data_seed", "rex_seed", "test_size",
    "rex_threshold", "rex_batch_size", "rex_mean", "rex_std",
}


def resolved_settings(cfg: Config, kind):
    """The settings that decide a run's results, with the seeds filled in."""
    cfg = replace(
        cfg,
        data_seed=get_seed(cfg, "data"),
        train_seed=get_seed(cfg, "train"),
        rex_seed=get_seed(cfg, "rex"),
    )
    drop = NOT_SETTINGS | (PRETRAIN_UNUSED if kind == "pretrain" else set())
    return {name: value for name, value in asdict(cfg).items() if name not in drop}


def _write_atomic(path, write):
    """Write to path.tmp, then rename, so a crash never leaves half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def save_checkpoint(model, path):
    _write_atomic(path, lambda tmp: torch.save(model.state_dict(), tmp))


def copy_checkpoint(source, path):
    _write_atomic(path, lambda tmp: shutil.copyfile(source, tmp))


def _git(*args):
    try:
        result = subprocess.run(["git", *args], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def start_run(run, cfg: Config, task, *, init_from=None):
    """Create the run's config.json the first time, and log this launch.

    task is "pretrain", "train" or "measure". measure needs an existing run.
    """
    run = Path(run)
    config_file = run / "config.json"

    if task == "measure":
        if not config_file.exists():
            raise FileNotFoundError(
                f"no run at {run}. Train it first, or pass the --run-name it was trained with"
            )
    elif not config_file.exists():
        kind = "pretrain" if task == "pretrain" else "fine-tune"
        config = {"kind": kind, "settings": resolved_settings(cfg, kind)}

        if init_from is not None:
            init_from = Path(init_from)
            init_config = init_from / "config.json"
            config["init_from"] = str(init_from)
            # a copy, so the record survives if the pretrain run is moved or deleted
            config["init_from_config"] = (
                json.loads(init_config.read_text()) if init_config.exists() else None
            )

        _write_atomic(config_file, lambda tmp: tmp.write_text(json.dumps(config, indent=2) + "\n"))

    status = _git("status", "--porcelain", "--untracked-files=no")
    launch = {
        "task": task,
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_uncommitted_changes": None if status is None else bool(status),
        "command": sys.argv,
        "job_id": os.environ.get("JOB_ID"),
        "host": socket.gethostname(),
        "device": str(get_device(cfg)),
        "torch": torch.__version__,
    }
    with open(run / "history.jsonl", "a") as f:
        f.write(json.dumps(launch) + "\n")
