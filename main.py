"""Run a task: python3 main.py {pretrain,train,measure,all} [flags].

The flags and how they become a Config are in src/cli.py.
"""
import torch
import torch.multiprocessing

from src.analysis.evaluate import measure_run
from src.cli import build_config, parse_args, print_dry_run
from src.config import Config
from src.train import pretrain, train
from src.utils.device import allowed_cpus, get_device
from src.utils.naming import latest_checkpoint, pretrain_run_dir, run_dir
from src.utils.lock import RunLocked, run_lock
from src.utils.runs import RunMismatch, start_run


# avoid overloading filedescriptor count
torch.multiprocessing.set_sharing_strategy('file_system')


def main(cfg: Config, task):
    get_device(cfg)  # fail now, before any data is loaded
    # one thread per core this job may use (under SLURM, its allocation, not the node)
    torch.set_num_threads(allowed_cpus())

    match task:
        case "pretrain":
            run = pretrain_run_dir(cfg)
            # held from checking the folder to the last epoch, so two jobs never train in it at once
            with run_lock(run, task, break_lock=cfg.break_lock):
                if start_run(run, cfg, "pretrain", final_epoch=cfg.pretrain.epochs):
                    print(f"Reusing the finished pretrain run {run}")
                else:
                    pretrain(cfg)
        case "train":
            pretrained = pretrain_run_dir(cfg)
            latest_checkpoint(pretrained)  # fail now if there is nothing to start from
            run = run_dir(cfg)
            with run_lock(run, task, break_lock=cfg.break_lock):
                if start_run(run, cfg, "train", final_epoch=cfg.train.epochs, init_from=pretrained):
                    print(f"Reusing the finished train run {run}")
                else:
                    train(cfg)
        case "measure":
            measure_run(cfg)
        case "all":
            for t in ("pretrain", "train", "measure"):
                main(cfg, t)


if __name__ == "__main__":
    args = parse_args()
    try:
        cfg = build_config(args)
    # e.g. junk that doesn't fit the dataset, or a --run folder that can't be read
    except (ValueError, RunMismatch, FileNotFoundError) as error:
        raise SystemExit(f"error: {error}")

    if args.dry_run:
        print_dry_run(cfg, args.task)
    else:
        try:
            main(cfg, args.task)
        except (RunMismatch, RunLocked, FileNotFoundError) as error:
            raise SystemExit(f"error: {error}")
