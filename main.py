import argparse
from dataclasses import asdict, fields, replace

import torch
import torch.multiprocessing

from src.utils.load import load_model
from src.train import pretrain, train
from src.analysis.evaluate import measure, measure_parallel, start_rex_workers
from src.config import Config
from src.data import DATASETS, JUNK, get_measure_mix, resolve_config
from src.utils.device import DEVICES, get_device
from src.utils.naming import (latest_checkpoint, list_checkpoints, pretrain_run_dir,
                              per_image_path, results_dir, results_path, run_dir)
from src.utils.phase import PHASES, for_phase
from src.utils.precision import PRECISIONS, resolve_precision
from src.utils.profiling import PROFILE_MODES
from src.utils.runs import RunMismatch, start_run
from src.utils.seed import DEFAULT_SEEDS, get_seed


# avoid overloading filedescriptor count
torch.multiprocessing.set_sharing_strategy('file_system')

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


def _config_flags():
    """Flags shared by every task. Each dest is the name of a Config field.

    All default to None ("not given"), so only supplied flags override Config.
    """
    flags = argparse.ArgumentParser(add_help=False)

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
    data.add_argument("--norm-std", type=float, nargs="+", metavar="STD",
                      help="normalisation std, one value per channel (default: the dataset's)")
    data.add_argument("--imagenet-root", help="ImageNet folder")
    data.add_argument("--num-workers", type=int, help="DataLoader worker processes")
    data.add_argument("--batch-size", type=positive_int)
    data.add_argument("--junk-fraction", dest="ood_mix", type=fraction,
                      help="share of the mixed set that is OOD (with --junk none: of measure's "
                           "--junk-measure mix only)")

    training = flags.add_argument_group("training")
    training.add_argument("--model", help="timm model name")
    training.add_argument("--pretrain-epochs", type=positive_int)
    training.add_argument("--train-epochs", type=positive_int, help="train epochs (after pretraining)")
    training.add_argument("--save-every", type=positive_int,
                          help="save a checkpoint every N train epochs")
    training.add_argument("--lr", type=float, help="learning rate, for both pretrain and train")
    training.add_argument("--wd", type=float, help="weight decay, for both pretrain and train")
    training.add_argument("--train-label-smoothing", type=fraction,
                          help="label smoothing of the training loss, for both pretrain and train")
    training.add_argument("--val-label-smoothing", type=fraction)
    for name, kind in (("lr", float), ("wd", float), ("train-label-smoothing", fraction)):
        for phase in PHASES:
            training.add_argument(f"--{name}.{phase}",
                                  dest=f"{name.replace('-', '_')}_{phase}", type=kind,
                                  help=f"overrides --{name} for {phase}")

    precision = flags.add_argument_group(
        "precision", "number format for training and validation (not measure)"
    )
    precision.add_argument("--precision", choices=PRECISIONS,
                           help="for both pretrain and train")
    precision.add_argument("--precision.pretrain", dest="precision_pretrain",
                           choices=PRECISIONS, help="overrides --precision for pretrain")
    precision.add_argument("--precision.train", dest="precision_train",
                           choices=PRECISIONS, help="overrides --precision for train")
    precision.add_argument("--gradient-scaling", action=argparse.BooleanOptionalAction,
                           help="force scaling on or off (default: on only for fp16)")

    seeds = flags.add_argument_group("seeds")
    seeds.add_argument("--seed", type=seed_value,
                       help="sets the data, pretrain, train and rex seeds")
    seeds.add_argument("--data-seed", type=seed_value,
                       help="which images are mixed and measured (default: 0)")
    seeds.add_argument("--pretrain-seed", type=seed_value,
                       help="pretraining's init, shuffling, augmentation, dropout (default: 42)")
    seeds.add_argument("--train-seed", type=seed_value,
                       help="the same for the train run (default: 42)")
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
    runs.add_argument("--overwrite", action="store_true", default=None,
                      help="replace a run that has different settings, or rerun a finished one")

    flags.add_argument("--dry-run", action="store_true",
                       help="print the resolved config and paths, then exit")

    return flags


def build_config(args):
    overrides = {
        f.name: getattr(args, f.name)
        for f in fields(Config)
        if getattr(args, f.name, None) is not None
    }
    # lists from nargs="+" become tuples, like the Config defaults
    overrides = {name: tuple(value) if isinstance(value, list) else value
                 for name, value in overrides.items()}
    # defaults, then the dataset's preset (e.g. mnist: MLP, FashionMNIST junk),
    # then the flags given, which always win
    dataset = overrides.get("dataset", Config().dataset)
    cfg = replace(Config(), **DATASETS[dataset].preset)
    # fills the settings the dataset decides (classes, junk label, image size,
    # normalisation) and rejects unknown or incompatible dataset/junk names
    return resolve_config(replace(cfg, **overrides))


def print_dry_run(cfg: Config, task):
    print(f"task: {task}")
    for name, value in asdict(cfg).items():
        print(f"{name} = {value!r}")
    print("seeds in use: "
          + ", ".join(f"{kind} {get_seed(cfg, kind)}" for kind in DEFAULT_SEEDS))
    device = get_device(cfg)
    for phase in PHASES:
        name, scaling = resolve_precision(cfg, phase, device)
        phase_cfg = for_phase(cfg, phase)
        print(f"{phase} on {device}: precision {name}, "
              f"gradient scaling {'on' if scaling else 'off'}, lr {phase_cfg.lr}, "
              f"wd {phase_cfg.wd}, label smoothing {phase_cfg.train_label_smoothing}")
    print(f"pretrain run: {pretrain_run_dir(cfg)}")
    print(f"train run: {run_dir(cfg)}")
    print(f"results: {results_dir(cfg, run_dir(cfg))}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Train-test loop for models with OOD classes"
    )
    subparsers = parser.add_subparsers(dest="task", metavar="task", required=True)

    config_flags = _config_flags()
    for name, help_text in TASKS.items():
        subparsers.add_parser(name, help=help_text, description=help_text,
                              parents=[config_flags])

    return parser.parse_args(argv)


def main(cfg: Config, task):
    device = get_device(cfg)  # fail now, before any data is loaded

    match task:
        case "pretrain":
            run = pretrain_run_dir(cfg)
            if start_run(run, cfg, "pretrain", final_epoch=cfg.pretrain_epochs):
                print(f"Reusing the finished pretrain run {run}")
            else:
                pretrain(cfg)
        case "train":
            pretrained = pretrain_run_dir(cfg)
            latest_checkpoint(pretrained)  # fail now if there is nothing to start from
            run = run_dir(cfg)
            if start_run(run, cfg, "train", final_epoch=cfg.train_epochs, init_from=pretrained):
                print(f"Reusing the finished train run {run}")
            else:
                train(cfg)
        case "measure":
            run = run_dir(cfg)
            results = results_dir(cfg, run)
            # checks the run and results/<name>/measure.json; --overwrite empties the folder
            start_run(run, cfg, "measure", results=results)

            # every checkpoint the run saved, 0 (the starting weights) to the last,
            # except those already measured with these settings
            todo = []
            for epoch, checkpoint in list_checkpoints(run):
                if results_path(results, epoch).exists() and per_image_path(results, epoch).exists():
                    print(f"Checkpoint {epoch} already measured: skipping")
                else:
                    todo.append((epoch, checkpoint))

            if not todo:
                print(f"Every checkpoint in {run} is already measured in {results.name}")
                return

            # built once: the data seed fixes which images are in it, so every
            # checkpoint is measured on the same images
            mix_test = get_measure_mix(cfg)

            if cfg.rex_workers > 1:
                if cfg.profile == "torch":
                    print("--profile torch: measure is not profiled with --rex-workers > 1 "
                          "(only training is); use --rex-workers 1 to profile measure")
                # one pool for every checkpoint: workers build the images once
                with start_rex_workers(cfg) as pool:
                    for epoch, checkpoint in todo:
                        measure_parallel(cfg, pool, checkpoint, mix_test, results, epoch)
                return

            for i, (epoch, checkpoint) in enumerate(todo):
                model = load_model(cfg, checkpoint)
                # --profile torch records only the first checkpoint measured
                measure(cfg, model, mix_test, results, epoch, torch_profile=(i == 0))

                del model
                if device == "cuda":
                    torch.cuda.empty_cache()
        case "all":
            for t in [
                "pretrain",
                "train",
                "measure"
            ]:
                main(cfg, t)


if __name__ == "__main__":
    args = parse_args()
    try:
        cfg = build_config(args)
    except ValueError as error:  # e.g. junk that doesn't fit the dataset
        raise SystemExit(f"error: {error}")

    if args.dry_run:
        print_dry_run(cfg, args.task)
    else:
        try:
            main(cfg, args.task)
        except (RunMismatch, FileNotFoundError) as error:
            raise SystemExit(f"error: {error}")
