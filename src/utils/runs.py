"""Run folders: checking them, config.json, history.jsonl, checkpoints and resume.pt."""
import hashlib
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

from src.config import PHASES, Config, get_setting, tagged
from src.data import dataset_config
from src.utils.device import get_device
from src.utils.naming import checkpoint_path, list_checkpoints, metrics_path, resume_path
from src.utils.precision import resolve_precision
from src.utils.resume import RESUME_VERSION


# Which settings each kind of run ("pretrain" or "train") compares and records
# comes from the tags on the Config fields (setting(...) in src/config.py).
# They're keyed by setting name, as the flags: "lr.train" for cfg.train.lr.

# Settings that change what training produces. The guard compares these.
COMPARED = {kind: tagged("phase", kind) for kind in PHASES}

# Recorded in config.json but not compared: they say where or how fast,
# not what is trained.
RECORDED = {kind: tagged("recorded", kind) for kind in PHASES}

# measure may run on another device, so it ignores the train run's resolved precision
NOT_COMPARED_BY_MEASURE = {"precision.train", "gradient_scaling.train"}


class RunMismatch(Exception):
    pass


# config.json's format. Bump it when its layout changes: a folder written by
# another version is refused rather than misread.
CONFIG_VERSION = 2


def settings_hash(settings):
    """A run's identity in one string: sha256 of its settings, keys sorted."""
    text = json.dumps(settings, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def read_config(run):
    """A run folder's config.json, or None if there is none. Refuses another format."""
    config_file = Path(run) / "config.json"
    if not config_file.exists():
        return None
    saved = json.loads(config_file.read_text())
    if saved.get("version") != CONFIG_VERSION:
        raise RunMismatch(
            f"{config_file} was written by older code (format {saved.get('version', 1)}, "
            f"this code reads {CONFIG_VERSION}). Retrain it (pretrain/train with --overwrite), "
            "delete the folder, or use another --init-from / --run-name."
        )
    return saved


def load_config(run, overrides=None):
    """The Config a train run was trained with, rebuilt from its folder, with overrides on top.

    Training settings come from its config.json and the copy of its pretrain's.
    Recorded settings (data folders, device, num_workers) aren't read: they say
    where it ran, so this machine's defaults or overrides apply.
    """
    run = Path(run)
    saved = read_config(run)
    if saved is None:
        raise FileNotFoundError(f"no run at {run}: it has no config.json")
    if saved["kind"] != "train":
        raise ValueError(f"{run} is a pretrain run; --run takes a train run folder")
    settings = {**saved["parent"]["config"]["settings"], **saved["settings"]}
    if settings.get("ood_mix") is None:
        # the control arm trained on no junk fraction: measure's fraction is its own
        settings.pop("ood_mix", None)
    # JSON stores tuples (e.g. norm_mean) as lists
    settings = {name: tuple(v) if isinstance(v, list) else v for name, v in settings.items()}
    # point the folder settings at run, so run_dir(cfg) is run itself
    where = {"init_from": str(run.parent), "run_name": run.name}
    return dataset_config({**settings, **where, **(overrides or {})})


def _check_parent(run, saved):
    """For a train run: its pretrain must still be the one it was trained from.

    A train run sits inside its pretrain run's folder, so the parent is run.parent
    (wherever the tree has been moved). Its config.json is compared by hash with
    the copy taken when the train run started.
    """
    parent = saved.get("parent")
    if parent is None:  # a pretrain run
        return
    current = read_config(Path(run).parent)
    if current is None:
        print(f"warning: the pretrain run {Path(run).parent} is gone; "
              "using the copy of its config.json kept in this run")
        return
    if current["settings_hash"] != parent["settings_hash"]:
        changed = _differences(parent["config"]["settings"], current["settings"])
        raise RunMismatch(
            f"the pretrain run {Path(run).parent} has changed since {run} was trained from it:\n"
            + "\n".join(changed or ["  (same settings, but the pretrain run was recreated)"])
            + "\nThis train run's weights came from the old pretrain. Retrain it, or restore the pretrain."
        )


def run_settings(cfg: Config, kind):
    """The settings that decide a run's results, resolved for its phase."""
    settings = {name: get_setting(cfg, name) for name in COMPARED[kind]}
    # resolved, because "auto" means fp16 on one machine and fp32 on another
    precision, scaling = resolve_precision(getattr(cfg, kind), get_device(cfg))
    settings[f"precision.{kind}"], settings[f"gradient_scaling.{kind}"] = precision, scaling
    if kind == "train" and cfg.junk == "none":
        # the control arm trains on no junk, so no fraction; measure compares its own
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


def save_resume(run, state):
    write_atomic(resume_path(run), lambda tmp: torch.save(state, tmp))


def read_resume(run, expected_hash):
    """The run's resume.pt if it belongs to its config.json (by settings_hash), else None.

    mmap: tensors are read from disk only when used, so checking the epoch and
    hash of a large state is cheap.
    """
    path = resume_path(run)
    if not path.exists():
        return None
    try:
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except Exception as error:  # written atomically, so this is a damaged disk or file
        print(f"warning: can't read {path} ({error}); not resuming from it")
        return None
    if state.get("version") != RESUME_VERSION:
        print(f"warning: {path} was written by other code (format {state.get('version')}); not resuming from it")
        return None
    if state["settings_hash"] != expected_hash:
        print(f"warning: {path} belongs to another run (settings hash differs); not resuming from it")
        return None
    return state


def _prune_after(run, epoch):
    """Delete what an interrupted epoch after `epoch` left: its checkpoints and metrics lines.

    resume.pt is written last in an epoch, so a run killed during epoch k+1
    may have its metrics line, or even its checkpoint, but resumes from k.
    """
    for e, path in list_checkpoints(run):
        if e > epoch:
            path.unlink()
    metrics = metrics_path(run)
    if metrics.exists():
        lines = metrics.read_text().splitlines(keepends=True)
        kept = [line for line in lines if line.strip() and json.loads(line)["epoch"] <= epoch]
        write_atomic(metrics, lambda tmp: tmp.write_text("".join(kept)))


def _clear_outputs(run):
    """Delete a run's checkpoints, results, metrics and resume state (not the train runs inside it)."""
    for name in ("checkpoints", "results"):
        shutil.rmtree(run / name, ignore_errors=True)
    for path in (metrics_path(run), resume_path(run), resume_path(run).with_name("resume.pt.tmp")):
        path.unlink(missing_ok=True)


def _train_runs_inside(run):
    return sorted(p.name for p in run.iterdir() if (p / "config.json").exists())


def git_commit():
    return _git("rev-parse", "HEAD")


def _git(*args):
    try:
        result = subprocess.run(["git", *args], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def measure_settings(cfg: Config):
    """The settings that decide measure's results. The guard compares these."""
    settings = {name: get_setting(cfg, name) for name in tagged("phase", "measure")}
    if cfg.junk_measure == "none":
        # measured on the base test set alone: the fraction means nothing
        settings["ood_mix"] = None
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
                **{name: get_setting(cfg, name) for name in tagged("recorded", "measure")},
                "rex_xai_version": version("rex-xai"),
                "device": str(get_device(cfg)),
            },
        }
        write_atomic(measure_file, lambda tmp: tmp.write_text(json.dumps(record, indent=2) + "\n"))

    return outcome


def _preset_files(argv):
    """{path: sha256 of its contents} for each @preset file on the command line.

    command records "@presets/x.txt", not what the file held; the hash shows
    whether the file has changed since. (The settings themselves are in config.json.)
    """
    return {arg[1:]: hashlib.sha256(Path(arg[1:]).read_bytes()).hexdigest()
            for arg in argv if arg.startswith("@") and Path(arg[1:]).is_file()}


# SLURM's description of the job, recorded at each launch. A requeued job keeps
# its SLURM_JOB_ID; SLURM_RESTART_COUNT says how many times it was requeued.
_SLURM_VARS = ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_RESTART_COUNT",
               "SLURM_JOB_PARTITION", "SLURM_CPUS_PER_TASK", "SLURM_JOB_NODELIST")


def _slurm():
    """The SLURM variables set for this process, or None outside SLURM."""
    found = {name: os.environ[name] for name in _SLURM_VARS if name in os.environ}
    return found or None


def _log_launch(run, cfg, task, outcome, results=None):
    status = _git("status", "--porcelain", "--untracked-files=no")
    launch = {
        "task": task,
        "outcome": outcome,
        **({"results": str(Path(results).relative_to(run))} if results is not None else {}),
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "git_uncommitted_changes": None if status is None else bool(status),
        "command": sys.argv,
        "presets": _preset_files(sys.argv[1:]),
        "job_id": os.environ.get("JOB_ID"),  # Kubernetes
        "slurm": _slurm(),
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
    kind = "pretrain" if task == "pretrain" else "train"
    config_file = run / "config.json"
    saved = None if (cfg.overwrite and task != "measure") else read_config(run)
    settings = run_settings(cfg, kind)

    if task == "measure":
        if saved is None:
            raise FileNotFoundError(
                f"no run at {run}. Train it first, or pass --run with its folder"
            )
        _check_parent(run, saved)
        changed = _differences(saved["settings"], settings, ignore=NOT_COMPARED_BY_MEASURE)
        if changed:
            raise RunMismatch(
                f"{run} was trained with different settings:\n" + "\n".join(changed)
                + "\nPass the settings it was trained with."
            )
        if not checkpoint_path(run, cfg.train.epochs).exists():
            # an unfinished run's later checkpoints may still change (resume
            # prunes them), and it may be training right now
            raise RunMismatch(
                f"{run} hasn't finished training (no checkpoint for epoch {cfg.train.epochs}). "
                "Run train with the same settings to resume it, then measure."
            )
        outcome = _prepare_results(results, cfg)
        _log_launch(run, cfg, task, outcome, results=results)
        return False

    outcome = "started"
    if cfg.overwrite and config_file.exists():
        inside = _train_runs_inside(run) if kind == "pretrain" else []
        if inside:
            raise RunMismatch(
                f"--overwrite would replace the pretrain run {run}, but these train runs "
                f"were trained from it: {', '.join(inside)}. Delete them first, "
                "or use a different --init-from or --seed.pretrain."
            )
        print(f"--overwrite: deleting the checkpoints and results in {run}")
        _clear_outputs(run)
        config_file.unlink()
        outcome = "overwritten"
    elif saved is not None:
        changed = _differences(saved["settings"], settings)
        if changed:
            new_name = "--init-from" if kind == "pretrain" else "--run-name"
            raise RunMismatch(
                f"{run} already holds a run with different settings:\n" + "\n".join(changed)
                + f"\nUse {new_name} for a new run, or --overwrite to replace this one."
            )
        _check_parent(run, saved)
        if checkpoint_path(run, final_epoch).exists():
            # left if it was killed between the last checkpoint and deleting resume.pt
            resume_path(run).unlink(missing_ok=True)
            _log_launch(run, cfg, task, "skipped: already finished")
            return True
        state = read_resume(run, saved["settings_hash"])
        if state is not None:
            epoch = state["epoch"]
            print(f"{run} didn't finish: resuming after epoch {epoch}")
            _prune_after(run, epoch)
            outcome = f"resumed from epoch {epoch}"
            now = git_commit()
            if state["git_commit"] != now:
                print(f"warning: epochs up to {epoch} were trained with commit {state['git_commit']}, "
                      f"the rest will be trained with {now}")
                outcome += f" (code changed: {state['git_commit']} -> {now})"
        else:
            print(f"{run} has the same settings but didn't finish, and has no resume state: starting it again")
            _clear_outputs(run)
            outcome = "restarted"

    if saved is None:
        config = {
            "version": CONFIG_VERSION,
            "kind": kind,
            "settings": settings,
            "settings_hash": settings_hash(settings),
            "recorded": {name: get_setting(cfg, name) for name in RECORDED[kind]},
        }
        if init_from is not None:
            parent = read_config(init_from)
            config["parent"] = {
                "path": str(init_from),
                "settings_hash": parent["settings_hash"],
                # a copy, so the record survives if the pretrain run is moved or deleted
                "config": parent,
            }
        write_atomic(config_file, lambda tmp: tmp.write_text(json.dumps(config, indent=2) + "\n"))

    _log_launch(run, cfg, task, outcome)
    return False
