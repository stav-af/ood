"""The command line: flags, their value checks, and building the Config.

Every flag's dest is a setting name: a Config field ("model"), or a field of
one phase's block ("lr.train", from --lr.train). build_config applies the flags
given on top of the defaults and the dataset's preset. A flag whose dest isn't
a setting name would be accepted and silently ignored, so _check_dests refuses it.
"""
import argparse
import math
import shlex
from dataclasses import asdict
from pathlib import Path

from src.config import PHASES, Config, setting_names
from src.data import DATASETS, JUNK, dataset_config
from src.utils.device import DEVICES, get_device
from src.utils.naming import pretrain_run_dir, results_dir, run_dir
from src.utils.precision import PRECISIONS, resolve_precision
from src.utils.profiling import PROFILE_MODES
from src.utils.runs import COMPARED, load_config, read_config


TASKS = {
    "pretrain": "pretrain on the base dataset only (no junk)",
    "train": "train on the base + OOD mix, from the pretrain run (or the base alone with --junk none)",
    "measure": "measure ReX explanation sizes for the saved checkpoints",
    "all": "run pretrain, train and measure in order",
}


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def non_negative_int(text):
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be 0 or more, got {value}")
    return value


def positive_float(text):
    value = float(text)
    if not (math.isfinite(value) and value > 0):
        raise argparse.ArgumentTypeError(f"must be a number above 0, got {text}")
    return value


def non_negative_float(text):
    value = float(text)
    if not (math.isfinite(value) and value >= 0):
        raise argparse.ArgumentTypeError(f"must be a number from 0 up, got {text}")
    return value


def fraction(text):
    value = float(text)
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be between 0 and 1, got {value}")
    return value


def seed_value(text):
    value = int(text)
    if not 0 <= value < 2**32:  # NumPy's accepted range
        raise argparse.ArgumentTypeError(f"must be from 0 to 2**32 - 1, got {value}")
    return value


# The per-phase flags, --X.pretrain and --X.train (dashes for underscores),
# with their value checks. Each sets the field of the same name in that phase's
# block (PhaseConfig in src/config.py).
PHASE_FLAGS = {
    "epochs": {"type": positive_int},
    "seed": {"type": seed_value},
    "lr": {"type": positive_float},
    "wd": {"type": non_negative_float},
    "label-smoothing": {"type": fraction},
    "precision": {"choices": PRECISIONS},
    "gradient-scaling": {"action": argparse.BooleanOptionalAction},  # default: on only for fp16
    "save-every": {"type": positive_int},
}

# Those that also have a plain --X, which sets both phases
SHARED = ("lr", "wd", "label-smoothing", "precision", "gradient-scaling")


def _shared_dest(name):
    return name.replace("-", "_")


def _config_flags():
    """Flags shared by every task. Each dest is the name of a Config field.

    All default to None ("not given"), so only supplied flags override Config.
    """
    flags = argparse.ArgumentParser(add_help=False, allow_abbrev=False)

    data = flags.add_argument_group("data")
    data.add_argument("--dataset", choices=list(DATASETS), help="base dataset (default: cifar100)")
    data.add_argument("--junk", choices=list(JUNK),
                      help="where the junk images come from; none: the control arm, "
                           "trained on the base dataset only (default: the dataset's preset)")
    data.add_argument("--junk-measure", choices=list(JUNK),
                      help="junk mixed into the images measure explains (default: the run's own "
                           "--junk); e.g. --junk none --junk-measure fashion measures the control "
                           "on the same images as the fashion run")
    data.add_argument("--data-root", help="folder holding the cifar subfolder")
    data.add_argument("--norm-mean", type=float, nargs="+", metavar="MEAN",
                      help="normalisation mean, one value per channel (default: the dataset's)")
    data.add_argument("--norm-std", type=positive_float, nargs="+", metavar="STD",
                      help="normalisation std, one value per channel (default: the dataset's)")
    data.add_argument("--imagenet-root", help="ImageNet folder")
    data.add_argument("--num-workers", type=non_negative_int,
                      help="DataLoader worker processes (0: load in the main process)")
    data.add_argument("--batch-size", type=positive_int)
    data.add_argument("--junk-fraction", dest="ood_mix", type=fraction,
                      help="share of the mixed set that is OOD (with --junk none: of measure's "
                           "--junk-measure mix only)")

    training = flags.add_argument_group(
        "training", "--X.pretrain and --X.train set X for one phase; where there is "
                    "a plain --X, it sets both, and --X.phase wins over it"
    )
    training.add_argument("--model", help="timm model name")
    training.add_argument("--val-label-smoothing", type=fraction)
    for name, extra in PHASE_FLAGS.items():
        if name in SHARED:
            training.add_argument(f"--{name}", **extra, help="for both pretrain and train")
        for phase in PHASES:
            # argparse makes the dest from the flag: --label-smoothing.train gives
            # label_smoothing.train, the setting's name
            training.add_argument(f"--{name}.{phase}", **extra, help=f"for {phase}")

    seeds = flags.add_argument_group("seeds", "each phase's own seed is --seed.pretrain / --seed.train")
    seeds.add_argument("--data-seed", type=seed_value,
                       help="which junk images are mixed in, and which images measure explains (default: 0)")
    seeds.add_argument("--rex-seed", type=seed_value,
                       help="ReX's explanation search (default: 0)")

    measuring = flags.add_argument_group("measure")
    measuring.add_argument("--n-samples", dest="test_size", type=positive_int,
                           help="number of images to measure")
    measuring.add_argument("--rex-threshold", type=fraction)
    measuring.add_argument("--rex-mask-value", type=float,
                           help="value hidden pixels get, in the normalised numbers the model "
                                "sees (default: 0)")
    measuring.add_argument("--rex-workers", type=positive_int,
                           help="processes to split the measured images across (default: 1); "
                                "speed only: results are the same")
    measuring.add_argument("--rex-batch-size", type=positive_int,
                           help="speed only: doesn't change results")
    measuring.add_argument("--results-name",
                           help="results folder inside the run "
                                "(default: built from the measure settings, e.g. n100-t0.5-r0)")

    system = flags.add_argument_group("system")
    system.add_argument("--device", choices=DEVICES, help="default: auto")

    profiling = flags.add_argument_group(
        "profiling", "doesn't change results; files go to <run>/logs and <run>/profile"
    )
    profiling.add_argument("--profile", choices=PROFILE_MODES,
                           help="timers: per-epoch and per-checkpoint timings; torch: "
                                "torch.profiler over a few steps (default: none)")
    profiling.add_argument("--profile-steps", type=positive_int,
                           help="torch: training steps to record (default: 20); measure records at most 3 images")

    runs = flags.add_argument_group(
        "runs", "where outputs go: <runs-dir>/<dataset>/<model>/<pretrain run>/<train run>/"
    )
    runs.add_argument("--runs-dir", help="root folder for runs (default: runs)")
    runs.add_argument("--init-from",
                      help="pretrain run folder that pretrain writes and train starts from "
                           "(default: <runs-dir>/<dataset>/<model>/pretrain-e<pretrain epochs>-s<pretrain seed>)")
    runs.add_argument("--run-name",
                      help="train run inside the pretrain run, written by train and read by "
                           "measure (default: built from the junk source, fraction and seeds, e.g. imagenet0.2-d0-t42)")
    runs.add_argument("--run",
                      help="measure only: the train run folder to measure. Its training settings "
                           "come from its config.json, so only measure, speed and device flags may be given")
    runs.add_argument("--overwrite", action="store_true", default=None,
                      help="replace a run that has different settings, or rerun a finished one")
    runs.add_argument("--break-lock", action="store_true", default=None,
                      help="train in a run folder even if its lock.json says another process holds it "
                           "and that can't be checked (e.g. it was started on another machine)")

    flags.add_argument("--dry-run", action="store_true",
                       help="print the resolved config and paths, then exit")

    _check_dests(flags)
    return flags


# flags that aren't Config fields: argparse's own --help, --dry-run, and --run
# (a folder that settings are read from)
_NOT_CONFIG = {"help", "dry_run", "run"}

# flag names for settings whose flag isn't simply --<name with dashes>
_FLAG_NAMES = {"ood_mix": "--junk-fraction", "test_size": "--n-samples"}


def _flag(name):
    return _FLAG_NAMES.get(name, "--" + name.replace("_", "-"))


def _check_dests(flags):
    """Refuse a flag whose dest isn't a setting name: build_config would never read it."""
    names = setting_names() | {_shared_dest(name) for name in SHARED}
    stray = [action.dest for action in flags._actions
             if action.dest not in names and action.dest not in _NOT_CONFIG]
    if stray:
        raise TypeError(f"flags with no setting to set: {', '.join(stray)}. Each flag's dest "
                        "must be a setting name: a Config field, or field.phase")


def build_config(args):
    """The Config from, in order: defaults, the dataset's preset, the shared
    flags given (--lr), then the rest of the flags given (--lr.train wins)."""
    # flags given, by setting name; lists from nargs="+" become tuples, like the defaults
    given = {name: tuple(value) if isinstance(value, list) else value
             for name, value in vars(args).items()
             if value is not None and name not in _NOT_CONFIG and name != "task"}
    shared = {}
    for name in map(_shared_dest, SHARED):
        if name in given:
            value = given.pop(name)
            shared.update({f"{name}.{phase}": value for phase in PHASES})

    # given last, so --lr.train wins over the lr.train that --lr set
    flags = {**shared, **given}
    if args.run is not None:
        return _config_from_run(args.task, Path(args.run), flags)
    return dataset_config(flags)


def _config_from_run(task, run, flags):
    """measure --run: the training settings from run's folder, the rest from flags."""
    if task != "measure":
        raise ValueError(f"--run is for measure only (got {task}): a {task} run creates its "
                         "own folder; train starts from a pretrain folder with --init-from")
    saved = read_config(run)
    if saved is None:
        raise FileNotFoundError(f"no run at {run}: it has no config.json")
    # settings that decide the trained weights, and where the run is: all from the folder
    fixed = set(COMPARED["pretrain"]) | set(COMPARED["train"]) | {"init_from", "run_name", "runs_dir"}
    if saved["settings"].get("ood_mix") is None:
        fixed.discard("ood_mix")  # the control arm: measure's junk fraction is its own
    refused = sorted(_flag(name) for name in flags if name in fixed)
    if refused:
        raise ValueError(f"--run reads the training settings from {run / 'config.json'}; "
                         f"these flags would change them: {', '.join(refused)}")
    return load_config(run, flags)


def print_dry_run(cfg: Config, task):
    print(f"task: {task}")
    for name, value in asdict(cfg).items():
        print(f"{name} = {value!r}")
    print(f"seeds in use: data {cfg.data_seed}, pretrain {cfg.pretrain.seed}, "
          f"train {cfg.train.seed}, rex {cfg.rex_seed}")
    device = get_device(cfg)
    for phase in PHASES:
        block = getattr(cfg, phase)
        name, scaling = resolve_precision(block, device)
        print(f"{phase} on {device}: {block.epochs} epochs, precision {name}, "
              f"gradient scaling {'on' if scaling else 'off'}, lr {block.lr}, "
              f"wd {block.wd}, label smoothing {block.label_smoothing}, "
              f"save every {block.save_every or 'last only'}")
    print(f"pretrain run: {pretrain_run_dir(cfg)}")
    print(f"train run: {run_dir(cfg)}")
    print(f"results: {results_dir(cfg, run_dir(cfg))}")


class _Parser(argparse.ArgumentParser):
    """Reads preset files given as @path: each line holds flags as typed on the
    command line ("--lr.train 1e-3"); blank lines and # comments are skipped."""

    def convert_arg_line_to_args(self, arg_line):
        return shlex.split(arg_line, comments=True)


def parse_args(argv=None):
    """The command line, with any @preset file read in where it stands.

    A flag given twice keeps its last value, so flags after a preset win over it
    and flags before it lose.
    """
    parser = _Parser(description="Train-test loop for models with OOD classes",
                     fromfile_prefix_chars="@", allow_abbrev=False)
    subparsers = parser.add_subparsers(dest="task", metavar="task", required=True)

    config_flags = _config_flags()
    for name, help_text in TASKS.items():
        # allow_abbrev here too: a subparser doesn't take it from its parents,
        # and the flags are parsed by the subparser
        subparsers.add_parser(name, help=help_text, description=help_text,
                              parents=[config_flags], allow_abbrev=False)

    return parser.parse_args(argv)
