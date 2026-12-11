import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from src.models import build_model
from tqdm import tqdm

from src.data import get_base, get_train_mix
from src.utils.naming import checkpoint_path, latest_checkpoint, pretrain_run_dir, run_dir
from src.utils.runs import copy_checkpoint, save_checkpoint
from src.utils.phase import for_phase
from src.utils.profiling import EpochTimer, maybe_torch_profiler
from src.utils.load import load_model
from src.utils.device import get_device
from src.utils.precision import autocast, resolve_precision
from src.utils.seed import get_seed, seed_everything

from src.config import Config


def evaluate(cfg: Config, model, test_loader, *, device, precision, criterion=None):
    if criterion is None:
        criterion = nn.CrossEntropyLoss(label_smoothing=cfg.val_label_smoothing)

    model.eval()
    correct, total, loss_sum = 0, 0, 0.0
    with torch.no_grad(), autocast(device, precision):
        for x, y in test_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss_sum += loss.item() * y.size(0)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    return loss_sum / total, correct / total



def _train(cfg: Config, model, train_loader: DataLoader, test_loader: DataLoader, epochs=None, save_every=1, *, phase, run=None):
    if epochs is None:
        epochs = cfg.train_epochs

    print("Launching training")

    device = get_device(cfg)
    torch.backends.cudnn.benchmark = True

    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.train_label_smoothing)

    optimizer = optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    precision, scaling = resolve_precision(cfg, device)  # cfg is already for_phase'd
    print(f"{phase} precision: {precision}, gradient scaling: {'on' if scaling else 'off'}")
    scaler = torch.amp.GradScaler(device, enabled=scaling)

    # --profile: timers per epoch, or torch.profiler over a few steps (see profiling.py)
    timer = EpochTimer(cfg, run, phase)
    with maybe_torch_profiler(cfg, device, run, phase) as profiler:
        for epoch in range(1, epochs + 1):
            model.train()
            pbar = tqdm(train_loader, desc=f"epoch {epoch}/{epochs}", dynamic_ncols=True)
            running_loss = 0.0
            n = 0
            timer.start_epoch()

            for x, y in pbar:
                timer.batch_ready()
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)

                with profiler.region("forward"), autocast(device, precision):
                    logits = model(x)
                    loss = criterion(logits, y)

                with profiler.region("backward"):
                    scaler.scale(loss).backward()
                with profiler.region("optimizer"):
                    scaler.step(optimizer)
                    scaler.update()

                running_loss += loss.item() * y.size(0)
                n += y.size(0)
                pbar.set_postfix(loss=running_loss / n, lr=optimizer.param_groups[0]["lr"])
                timer.step_done(y.size(0))
                profiler.step()

                # skip for tests
                # break

            scheduler.step()
            eval_start = time.perf_counter()
            val_loss, val_acc = evaluate(cfg, model, test_loader, device=device, precision=precision)
            print(f"  val_loss={val_loss:.4f}  val_acc={val_acc*100:.2f}%")
            timer.end_epoch(epoch, time.perf_counter() - eval_start)

            # the last epoch is always saved; save_every=None saves only the last
            last = epoch == epochs
            if run is not None and (last or (save_every is not None and epoch % save_every == 0)):
                save_checkpoint(model, checkpoint_path(run, epoch))


def _launch_train(cfg: Config, train, test, *, phase, save_every, run=None, model=None, epochs=None):
    print("Begin training task")
    device = get_device(cfg)

    if model is None:
        print(f"Loading {cfg.model} architecture")
        model = build_model(cfg)
        
        print(f"Sending model to {device}")
        model.to(device)
    
    _train(cfg, model, train, test, epochs, save_every=save_every, phase=phase, run=run)
    return model


def pretrain(cfg: Config):
    cfg = for_phase(cfg, "pretrain")  # pretrain lr, wd and smoothing
    seed_everything(get_seed(cfg, "pretrain"))

    base_train, base_test = get_base(cfg)

    # save_every=None: only the final pretrain epoch is saved
    return _launch_train(cfg, base_train, base_test, epochs=cfg.pretrain_epochs, phase="pretrain",
                         save_every=None, run=pretrain_run_dir(cfg))


def train(cfg: Config):
    cfg = for_phase(cfg, "train")  # train lr, wd and smoothing
    seed_everything(get_seed(cfg, "train"))

    # fail before loading any data if there is no pretrained model
    start = latest_checkpoint(pretrain_run_dir(cfg))

    mix_train, mix_test = get_train_mix(cfg)

    run = run_dir(cfg)
    copy_checkpoint(start, checkpoint_path(run, 0))  # checkpoint 0: the starting weights

    model = _launch_train(cfg, mix_train, mix_test, model=load_model(cfg, start), phase="train",
                          save_every=cfg.save_every, run=run)
    return model

