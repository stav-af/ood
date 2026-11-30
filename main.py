import argparse
import os

import torch
import torch.multiprocessing

from src.utils.load import load_model
from src.train import pretrain, train
from src.analysis.evaluate import measure
from src.config import Config
from src.data import get_mixed_dataset


# avoid overloading filedescriptor count
torch.multiprocessing.set_sharing_strategy('file_system')

TASKS = {
    "pretrain": "train on the base dataset only",
    "train": "fine-tune on the base + OOD mix",
    "measure": "measure ReX explanation sizes for the saved checkpoints",
    "all": "run pretrain, train and measure in order",
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Train-test loop for models with OOD classes"
    )
    subparsers = parser.add_subparsers(dest="task", metavar="task", required=True)

    for name, help_text in TASKS.items():
        subparsers.add_parser(name, help=help_text, description=help_text)

    return parser.parse_args(argv)


def main(cfg: Config, task):
    job_id = os.environ.get("JOB_ID", "local")
    assert job_id, "No job ID"

    os.makedirs(f"models/{cfg.model}", exist_ok=True)

    match task:
        case "pretrain": pretrain(cfg)
        case "train": train(cfg)
        case "measure":
            for i in range(cfg.epochs):
                _, mix_test = get_mixed_dataset(cfg)
                
                model = load_model(cfg, epoch=i)
                measure(cfg, model, mix_test, idx=str(i))

                del model
                if torch.cuda.is_available():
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
    main(Config(), args.task)
