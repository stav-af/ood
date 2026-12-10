import sys
import os

import torch
import torch.multiprocessing

from src.utils.load import init_model
from src.train import _train
from src.config import Config
from src.data import filter_func_factory, ClassFilteredDataLoader, RelabelledDataLoader, get_base


torch.multiprocessing.set_sharing_strategy('file_system')

cfg = Config()

CLASS_COUNT = 106
HOLDOUT_COUNT = 10
TRAIN_CLASS_COUNT = 96
SPLITS = 2

N = TRAIN_CLASS_COUNT - TRAIN_CLASS_COUNT // SPLITS

def main(task):
    job_id = os.environ.get("JOB_ID", "local")
    assert job_id, "No job ID"

    os.makedirs(f"models/{cfg.model}", exist_ok=True)

    filter_funcs = filter_func_factory(SPLITS)
    match task:
        case "pretrain":
            base_train, base_test = get_base()
            models = []
            for i, f in enumerate(filter_funcs):
                model = init_model()

                # Stage 1: Learn ID classification
                train = ClassFilteredDataLoader(base_train, f, N)
                test = ClassFilteredDataLoader(base_test, f, N)

                _train(model, train, test, 60)

                # Stage 2: Learn surrogate OOD classification
                train = RelabelledDataLoader(base_train, f, N)
                test = RelabelledDataLoader(base_test, f, N)

                _train(model, train, test, cfg.epochs)

                models.append(model)
                torch.save(model.state_dict(), f"models/{cfg.model}/model_{i}.pt")

if __name__ == "__main__":
    main(sys.argv[1])
