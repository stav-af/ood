"""Run folders: checking them, config.json, history.jsonl and checkpoints."""
import json
import os
import shutil
import socket
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import torch

from src.config import Config
from src.utils.device import get_device
from src.utils.naming import checkpoint_path
from src.utils.phase import for_phase
from src.utils.precision import resolve_precision
from src.utils.seed import get_seed


# Settings that change what training produces. The guard compares these.
_SHARED = ("dataset", "model", "num_classes", "image_size", "norm_mean", "norm_std",
           "batch_size", "lr", "wd", "train_label_smoothing")
COMPARED = {
    "pretrain": _SHARED + ("pretrain_epochs",),
    "fine-tune": _SHARED + ("junk", "ood_label", "ood_mix", "epochs"),
}

# Recorded in config.json but not compared: they say where or how fast,
# not what is trained. (num_workers does change which random augmentations
# each image gets, but the guard ignores it on purpose.)
RECORDED = {
    "pretrain": ("data_root", "num_workers", "device", "val_label_smoothing"),
    "fine-tune": ("data_root", "imagenet_root", "num_workers", "device",
                  "val_label_smoothing", "save_every"),
}

# measure may run on another device, so it ignores the resolved precision
NOT_COMPARED_BY_MEASURE = {"precision", "gradient_scaling"}


class RunMismatch(Exception):
    pass


def run_settings(cfg: Config, kind):
    """The settings that decide a run's results, resolved for its phase."""
    phase = "pretrain" if kind == "pretrain" else "train"
    phase_cfg = for_phase(cfg, phase)

    settings = {name: getattr(phase_cfg, name) for name in COMPARED[kind]}
    # resolved, because "auto" means fp16 on one machine and fp32 on another
    settings["precision"], settings["gradient_scaling"] = resolve_precision(
        cfg, phase, get_device(cfg)
    )
    if kind == "pretrain":
        settings["seed"] = get_seed(cfg, "pretrain")
    else:
        settings["data_seed"] = get_seed(cfg, "data")
        settings["train_seed"] = get_seed(cfg, "train")
        if cfg.junk == "none":
            # the control arm uses no junk fraction; measure's fraction is its own
            settings["ood_mix"] = None

    # through JSON and back, so tuples become lists as they are in config.json
    return json.loads(json.dumps(settings))


def _differences(saved, now, ignore=()):
    return [
        f"  {name}: {saved.get(name, '(not set)')!r} saved, {now.get(name, '(not set)')!r} now"
        for name in sorted(set(saved) | set(now))
        if name not in ignore and saved.get(name) != now.get(name)
    ]


def write_atomic(path, write):
    """Write to path.tmp, then rename, so a crash never leaves half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def save_checkpoint(model, path):
    write_atomic(path, lambda tmp: torch.save(model.state_dict(), tmp))


def copy_checkpoint(source, path):
    write_atomic(path, lambda tmp: shutil.copyfile(source, tmp))


def _clear_outputs(run):
    """Delete a run's checkpoints and results (not the fine-tunes inside it)."""
    for name in ("checkpoints", "results"):
        shutil.rmtree(run / name, ignore_errors=True)


def _fine_tunes_inside(run):
    return sorted(p.name for p in run.iterdir() if (p / "config.json").exists())


def _git(*args):
    try:
        result = subprocess.run(["git", *args], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def measure_settings(cfg: Config):
    """The settings that decide measure's results. The guard compares these."""
    settings = {
        "n_samples": cfg.test_size,
        "rex_threshold": cfg.rex_threshold,
        "rex_seed": get_seed(cfg, "rex"),
        "rex_mask_value": cfg.rex_mask_value,
    }
    # only when measured on another junk mix than the run's own (--junk-measure),
    # so results measured on the run's own mix, older ones included, match
    if cfg.measure_junk != cfg.junk:
        settings["measure_junk"] = cfg.measure_junk
        settings["measure_fraction"] = None if cfg.measure_junk == "none" else cfg.ood_mix
    return settings


def _prepare_results(results, cfg: Config):
    """Check a results folder against its measure.json, or create it.

    Returns what happened: "started" or "overwritten".
    """
    results = Path(results)
    measure_file = results / "measure.json"
    saved = json.loads(measure_file.read_text()) if measure_file.exists() else None
    settings = measure_settings(cfg)
    outcome = "started"

    if saved is not None:
        if cfg.overwrite:
            print(f"--overwrite: deleting the results in {results}")
            shutil.rmtree(results)
            saved = None
            outcome = "overwritten"
        else:
            changed = _differences(saved["settings"], settings)
            if changed:
                raise RunMismatch(
                    f"{results} holds results measured with different settings:\n"
                    + "\n".join(changed)
                    + "\nUse --results-name for a new results folder, or --overwrite to replace these."
                )

    if saved is None:
        record = {
            "settings": settings,
            # recorded, not compared: batch size doesn't change results,
            # and a ReX upgrade shouldn't block measuring
            "recorded": {
                "rex_batch_size": cfg.rex_batch_size,
                "rex_xai_version": version("rex-xai"),
                "device": str(get_device(cfg)),
            },
        }
        write_atomic(measure_file, lambda tmp: tmp.write_text(json.dumps(record, indent=2) + "\n"))

    return outcome


def _log_launch(run, cfg, task, outcome, results=None):
    status = _git("status", "--porcelain", "--untracked-files=no")
    launch = {
        "task": task,
        "outcome": outcome,
        **({"results": str(Path(results).relative_to(run))} if results is not None else {}),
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


def start_run(run, cfg: Config, task, *, final_epoch=None, init_from=None, results=None):
    """Check the run folder before a task, and log the launch in it.

    task is "pretrain", "train" or "measure" (which also needs the results
    folder). Returns True when the run already finished with the same
    settings, so the task can be skipped. Raises RunMismatch when the folder
    holds a run, or results, with different settings.
    """
    run = Path(run)
    kind = "pretrain" if task == "pretrain" else "fine-tune"
    config_file = run / "config.json"
    saved = json.loads(config_file.read_text()) if config_file.exists() else None
    settings = run_settings(cfg, kind)

    if task == "measure":
        if saved is None:
            raise FileNotFoundError(
                f"no run at {run}. Train it first, or pass the settings or --run-name it was trained with"
            )
        changed = _differences(saved["settings"], settings, ignore=NOT_COMPARED_BY_MEASURE)
        if changed:
            raise RunMismatch(
                f"{run} was trained with different settings:\n" + "\n".join(changed)
                + "\nPass the settings it was trained with."
            )
        outcome = _prepare_results(results, cfg)
        _log_launch(run, cfg, task, outcome, results=results)
        return False

    outcome = "started"
    if saved is not None:
        changed = _differences(saved["settings"], settings)

        if cfg.overwrite:
            inside = _fine_tunes_inside(run) if kind == "pretrain" else []
            if inside:
                raise RunMismatch(
                    f"--overwrite would replace the pretrain run {run}, but these fine-tunes "
                    f"were trained from it: {', '.join(inside)}. Delete them first, "
                    "or use a different --init-from or --pretrain-seed."
                )
            print(f"--overwrite: deleting the checkpoints and results in {run}")
            _clear_outputs(run)
            config_file.unlink()
            saved = None
            outcome = "overwritten"
        elif changed:
            new_name = "--init-from" if kind == "pretrain" else "--run-name"
            raise RunMismatch(
                f"{run} already holds a run with different settings:\n" + "\n".join(changed)
                + f"\nUse {new_name} for a new run, or --overwrite to replace this one."
            )
        elif checkpoint_path(run, final_epoch).exists():
            _log_launch(run, cfg, task, "skipped: already finished")
            return True
        else:
            print(f"{run} has the same settings but didn't finish: starting it again")
            _clear_outputs(run)
            outcome = "restarted"

    if saved is None:
        config = {
            "kind": kind,
            "settings": settings,
            "recorded": {name: getattr(cfg, name) for name in RECORDED[kind]},
        }
        if init_from is not None:
            init_from = Path(init_from)
            config["init_from"] = str(init_from)
            # a copy, so the record survives if the pretrain run is moved or deleted
            config["init_from_config"] = json.loads((init_from / "config.json").read_text())
        write_atomic(config_file, lambda tmp: tmp.write_text(json.dumps(config, indent=2) + "\n"))

    _log_launch(run, cfg, task, outcome)
    return False
