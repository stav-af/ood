import sys
import os
import json

import timm
import torch
import torch.multiprocessing
from torch.utils.data import ConcatDataset

from src.utils.load import init_model
from src.train import _train
from src.config import Config
from src.registry import get_registry
from src.data import (filter_func_factory, ClassFilteredDataLoader,
                      RelabelledDataLoader, get_splits, make_loader,
                      TRAIN_CLASS_COUNT)
from src.aggregate import aggregate
from src.metrics import metrics


torch.multiprocessing.set_sharing_strategy('file_system')

cfg = Config()
reg = get_registry()


def main(task):
    job_id = os.environ.get("JOB_ID", "local")
    assert job_id, "No job ID"

    os.makedirs(f"models/{cfg.model}", exist_ok=True)

    filter_funcs = filter_func_factory(cfg.n_splits)
    slices = [(f.start, f.end) for f in filter_funcs]

    match task:
        case "pretrain":
            sp = get_splits()
            for i, f in enumerate(filter_funcs):
                n_known = TRAIN_CLASS_COUNT - (f.end - f.start)
                model = init_model(n_known + 1)

                # Stage 1: Learn ID classification
                train = ClassFilteredDataLoader(make_loader(sp["train"], True), f, n_known)
                test = ClassFilteredDataLoader(make_loader(sp["test"], False), f, n_known)
                _train(model, train, test, cfg.stage1_epochs, save_every=None)

                # Stage 2: Learn surrogate OOD classification
                train = RelabelledDataLoader(
                    make_loader(ConcatDataset([sp["train"], sp["exposure"]]), True), f, n_known)
                test = RelabelledDataLoader(
                    make_loader(ConcatDataset([sp["test"], sp["bad"]]), False), f, n_known)
                _train(model, train, test, cfg.epochs, save_every=None)

                torch.save(model.state_dict(), f"models/{cfg.model}/model_{i}.pt")

        case "eval":
            sp = get_splits()
            loader = make_loader(ConcatDataset([sp["test"], sp["hold"], sp["bad"]]), False)
            device = "cuda" if torch.cuda.is_available() else "cpu"

            all_logits, ys = [], None
            for i, f in enumerate(filter_funcs):
                n_known = TRAIN_CLASS_COUNT - (f.end - f.start)
                m = timm.create_model(cfg.model, pretrained=False, num_classes=n_known + 1)
                m.load_state_dict(torch.load(f"models/{cfg.model}/model_{i}.pt", map_location="cpu"))
                m.to(device).eval()

                L, Y = [], []
                with torch.no_grad():
                    for x, y in loader:
                        L.append(m(x.to(device)).float().cpu())
                        Y.append(y)
                all_logits.append(torch.cat(L))
                ys = torch.cat(Y)

            out = f"results/{cfg.model}/{job_id}"
            os.makedirs(out, exist_ok=True)
            torch.save({"y": ys, "logits": all_logits, "slices": slices}, f"{out}/logits.pt")

            results = {}
            for strat in ("max", "mean", "reject"):
                pred, ns = aggregate(all_logits, slices, TRAIN_CLASS_COUNT, strat)
                results[strat] = metrics(ys, pred, ns, TRAIN_CLASS_COUNT,
                                         reg["n_hold"], reg["order"])
                print(strat, results[strat])

            with open(f"{out}/metrics.json", "w") as fh:
                json.dump(results, fh, indent=1)


if __name__ == "__main__":
    main(sys.argv[1])