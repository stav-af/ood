import argparse
from dataclasses import asdict, fields, replace

import torch
import torch.multiprocessing

from src.utils.load import load_model
from src.train import pretrain, train
from src.analysis.evaluate import measure
from src.config import Config
from src.data import get_mixed_dataset
from src.utils.device import DEVICES, get_device
from src.utils.naming import list_checkpoints, pretrain_run_dir, results_path, run_dir
from src.utils.precision import PRECISIONS, resolve_precision
from src.utils.runs import start_run
from src.utils.seed import DEFAULT_SEEDS, get_seed


# avoid overloading filedescriptor count
torch.multiprocessing.set_sharing_strategy('file_system')

TASKS = {
    "pretrain": "train on the base dataset only",
    "train": "fine-tune on the base + OOD mix",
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
    data.add_argument("--data-root", help="folder holding the cifar subfolder")
    data.add_argument("--imagenet-root", help="ImageNet folder")
    data.add_argument("--num-workers", type=int, help="DataLoader worker processes")
    data.add_argument("--batch-size", type=positive_int)
    data.add_argument("--junk-fraction", dest="ood_mix", type=fraction,
                      help="share of the mixed set that is OOD")

    training = flags.add_argument_group("training")
    training.add_argument("--model", help="timm model name")
    training.add_argument("--pretrain-epochs", type=positive_int)
    training.add_argument("--epochs", type=positive_int, help="fine-tune epochs")
    training.add_argument("--save-every", type=positive_int,
                          help="save a checkpoint every N fine-tune epochs")
    training.add_argument("--lr", type=float, help="learning rate")
    training.add_argument("--wd", type=float, help="weight decay")
    training.add_argument("--train-label-smoothing", type=fraction)
    training.add_argument("--val-label-smoothing", type=fraction)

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
                       help="sets the data, train and rex seeds")
    seeds.add_argument("--data-seed", type=seed_value,
                       help="which images are mixed and measured (default: 0)")
    seeds.add_argument("--train-seed", type=seed_value,
                       help="model init, shuffling, augmentation, dropout (default: 42)")
    seeds.add_argument("--rex-seed", type=seed_value,
                       help="ReX's explanation search (default: 0)")

    measuring = flags.add_argument_group("measure")
    measuring.add_argument("--n-samples", dest="test_size", type=positive_int,
                           help="number of images to measure")
    measuring.add_argument("--rex-threshold", type=fraction)
    measuring.add_argument("--rex-batch-size", type=positive_int)

    system = flags.add_argument_group("system")
    system.add_argument("--device", choices=DEVICES, help="default: auto")

    runs = flags.add_argument_group("runs", "where outputs go: <runs-dir>/<model>/<run>/")
    runs.add_argument("--runs-dir", help="root folder for runs (default: runs)")
    runs.add_argument("--run-name",
                      help="fine-tune run that train writes and measure reads "
                           "(default: built from junk fraction and seeds, e.g. junk0.2-d0-t42)")
    runs.add_argument("--init-from",
                      help="pretrain run folder that pretrain writes and train starts from "
                           "(default: <runs-dir>/<model>/pretrain-e<pretrain epochs>-s<train seed>)")

    flags.add_argument("--dry-run", action="store_true",
                       help="print the resolved config and paths, then exit")

    return flags


def build_config(args):
    overrides = {
        f.name: getattr(args, f.name)
        for f in fields(Config)
        if getattr(args, f.name, None) is not None
    }
    return replace(Config(), **overrides)


def print_dry_run(cfg: Config, task):
    print(f"task: {task}")
    for name, value in asdict(cfg).items():
        print(f"{name} = {value!r}")
    print("seeds in use: "
          + ", ".join(f"{kind} {get_seed(cfg, kind)}" for kind in DEFAULT_SEEDS))
    device = get_device(cfg)
    for phase in ("pretrain", "train"):
        name, scaling = resolve_precision(cfg, phase, device)
        print(f"{phase} on {device}: precision {name}, "
              f"gradient scaling {'on' if scaling else 'off'}")
    print(f"pretrain run: {pretrain_run_dir(cfg)}")
    print(f"fine-tune run: {run_dir(cfg)}")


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
            start_run(pretrain_run_dir(cfg), cfg, "pretrain")
            pretrain(cfg)
        case "train":
            start_run(run_dir(cfg), cfg, "train", init_from=pretrain_run_dir(cfg))
            train(cfg)
        case "measure":
            run = run_dir(cfg)
            start_run(run, cfg, "measure")

            # every checkpoint the run saved, 0 (the starting weights) to the last
            for epoch, checkpoint in list_checkpoints(run):
                _, mix_test = get_mixed_dataset(cfg)

                model = load_model(cfg, checkpoint)
                measure(cfg, model, mix_test, results_path(run), idx=str(epoch))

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
    cfg = build_config(args)

    if args.dry_run:
        print_dry_run(cfg, args.task)
    else:
        main(cfg, args.task)
