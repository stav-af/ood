import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from src.models import build_model
from tqdm import tqdm

from src.data import get_base, get_train_mix
from src.utils.naming import checkpoint_path, latest_checkpoint, metrics_path, pretrain_run_dir, run_dir
from src.utils.runs import copy_checkpoint, save_checkpoint
from src.utils.profiling import EpochTimer, append_jsonl, maybe_torch_profiler
from src.utils.load import load_model
from src.utils.device import get_device
from src.utils.precision import autocast, resolve_precision
from src.utils.seed import seed_everything

from src.config import Config


def validate(cfg: Config, model, test_loader, *, device, precision, criterion=None):
    """(loss, accuracy) on test_loader, in eval mode: the validation numbers of an epoch."""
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


def _train(cfg: Config, model, train_loader: DataLoader, test_loader: DataLoader, *, phase, run=None):
    block = getattr(cfg, phase)  # cfg.pretrain or cfg.train
    epochs = block.epochs

    print("Launching training")

    device = get_device(cfg)
    torch.backends.cudnn.benchmark = True

    criterion = nn.CrossEntropyLoss(label_smoothing=block.label_smoothing)

    optimizer = optim.AdamW(model.parameters(), lr=block.lr, weight_decay=block.wd)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    precision, scaling = resolve_precision(block, device)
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
            # kept on the device, so counting it doesn't wait for the GPU every step
            train_correct = torch.zeros((), dtype=torch.long, device=device)
            epoch_lr = optimizer.param_groups[0]["lr"]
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
                train_correct += (logits.detach().argmax(dim=1) == y).sum()
                n += y.size(0)
                pbar.set_postfix(loss=running_loss / n, lr=optimizer.param_groups[0]["lr"])
                timer.step_done(y.size(0))
                profiler.step()

            scheduler.step()
            eval_start = time.perf_counter()
            val_loss, val_acc = validate(cfg, model, test_loader, device=device, precision=precision)
            train_acc = train_correct.item() / n
            print(f"  train_loss={running_loss / n:.4f}  train_acc={train_acc*100:.2f}%  "
                  f"val_loss={val_loss:.4f}  val_acc={val_acc*100:.2f}%")
            timer.end_epoch(epoch, time.perf_counter() - eval_start)
            if run is not None:
                append_jsonl(metrics_path(run), {
                    "phase": phase, "epoch": epoch, "lr": epoch_lr,
                    # over the epoch's training batches, as they were trained on:
                    # augmented, in train mode (dropout), while the weights moved
                    "train_loss": running_loss / n, "train_acc_running": train_acc,
                    "val_loss": val_loss, "val_acc": val_acc,
                })

            # the last epoch is always saved; save_every=None saves only the last
            last = epoch == epochs
            every = block.save_every
            if run is not None and (last or (every is not None and epoch % every == 0)):
                save_checkpoint(model, checkpoint_path(run, epoch))


def _launch_train(cfg: Config, train, test, *, phase, run=None, model=None):
    print("Begin training task")
    device = get_device(cfg)

    if model is None:
        print(f"Loading {cfg.model} architecture")
        model = build_model(cfg)
        
        print(f"Sending model to {device}")
        model.to(device)
    
    _train(cfg, model, train, test, phase=phase, run=run)
    return model


def pretrain(cfg: Config):
    seed_everything(cfg.pretrain.seed)

    base_train, base_test = get_base(cfg)

    return _launch_train(cfg, base_train, base_test, phase="pretrain", run=pretrain_run_dir(cfg))


def train(cfg: Config):
    seed_everything(cfg.train.seed)

    # fail before loading any data if there is no pretrained model
    start = latest_checkpoint(pretrain_run_dir(cfg))

    mix_train, mix_test = get_train_mix(cfg)

    run = run_dir(cfg)
    copy_checkpoint(start, checkpoint_path(run, 0))  # checkpoint 0: the starting weights

    model = _launch_train(cfg, mix_train, mix_test, model=load_model(cfg, start), phase="train",
                          run=run)
    return model

