import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

import timm                 # library of ready-made model architectures (resnet18, vit, ...)
from tqdm import tqdm       # progress bar

from src.data import get_base, get_mixed_dataset
from src.utils.naming import model_location, pretrained_model_location
from src.utils.load import load_model

from src.config import Config
cfg = Config()


# Test the model on a dataset without changing it. Returns (average loss, accuracy).
def evaluate(model, test_loader, criterion=nn.CrossEntropyLoss(label_smoothing=0.01), device='cuda'):
    model.eval()                                    # testing mode (turns off training-only behaviour)
    correct, total, loss_sum = 0, 0, 0.0
    # no_grad: don't track gradients (we're not learning here, so it's faster)
    # autocast: faster half-precision maths, only switched on with a GPU
    with torch.no_grad(), torch.cuda.amp.autocast(enabled=(device == "cuda")):
        for x, y in test_loader:                    # x = batch of images, y = their true labels
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model(x)                       # one score per class for each image
            loss = criterion(logits, y)             # how wrong the scores are
            loss_sum += loss.item() * y.size(0)
            pred = logits.argmax(dim=1)             # predicted class = the highest score
            correct += (pred == y).sum().item()     # count correct predictions
            total += y.size(0)
    return loss_sum / total, correct / total


# The training loop: show the model every training image, once per epoch, and update its weights.
def _train(model, train_loader: DataLoader, test_loader: DataLoader, epochs = cfg.epochs, save_every=1):
    print("Launching training")

    device = "cuda" if torch.cuda.is_available() else "cpu"   # GPU if there is one, else CPU
    torch.backends.cudnn.benchmark = True                      # GPU speed-up (does nothing on CPU)

    # loss function: measures how wrong the predictions are (label_smoothing makes it less over-confident)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # optimizer: changes the weights to reduce the loss (lr = step size, wd = weight decay)
    optimizer = optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    # scheduler: lowers the learning rate gradually over the epochs
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # scaler: needed for half-precision maths on a GPU (switched off on CPU)
    scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda"))


    for epoch in range(1, epochs + 1):
        model.train()                                # training mode
        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{epochs}", dynamic_ncols=True)
        running_loss = 0.0
        n = 0

        for x, y in pbar:                            # one batch at a time
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)    # clear what was learned from the last batch

            with torch.cuda.amp.autocast(enabled=(device == "cuda")):
                logits = model(x)                    # 1. predict
                loss = criterion(logits, y)          # 2. measure how wrong

            scaler.scale(loss).backward()            # 3. work out how each weight should change
            scaler.step(optimizer)                   # 4. change the weights
            scaler.update()

            # running average loss, shown on the progress bar
            running_loss += loss.item() * y.size(0)
            n += y.size(0)
            pbar.set_postfix(loss=running_loss / n, lr=optimizer.param_groups[0]["lr"])

            # skip for tests
            # break

        scheduler.step()                             # lower the learning rate for the next epoch
        val_loss, val_acc = evaluate(model, test_loader, device=device)   # test after each epoch
        print(f"  val_loss={val_loss:.4f}  val_acc={val_acc*100:.2f}%")

        # save a checkpoint (epoch_1.pth, epoch_2.pth, ...) so measure can load each one later
        if save_every is not None and epoch % save_every == 0:
            torch.save(model.state_dict(), model_location(epoch))


# Make a new model (if none is given) and train it.
def _launch_train(train, test, model=None, epochs=cfg.epochs, save_every=cfg.save_every):
    print("Begin training task")
    device = "cuda" if torch.cuda.is_available() else 'cpu'

    if model is None:
        print(f"Loading {cfg.model} architecture")
        # a fresh, untrained model with one output per class (species + dustbin)
        model = timm.create_model(cfg.model, pretrained=False, num_classes=cfg.num_classes)

        print(f"Sending model to {device}")
        model.to(device)

    _train(model, train, test, epochs, save_every=save_every)
    return model


# STEP 1 (python3 main.py pretrain): train a new model on the species only (no 'bad' images).
def pretrain():
    base_train, base_test = get_base()               # species images, split 80/20

    model = _launch_train(base_train, base_test, epochs=cfg.epochs, save_every=None)
    torch.save(model.state_dict(), pretrained_model_location())   # saved as pretrained.pth (checkpoint 0)

    return model


# STEP 2 (python3 main.py train): keep training the pretrained model on species + 'bad' (dustbin) images.
def train():
    mix_train, mix_test = get_mixed_dataset()        # 80% species, 20% 'bad' labelled as the dustbin

    model = _launch_train(mix_train, mix_test, model=load_model())   # load_model() = pretrained.pth
    return model
    