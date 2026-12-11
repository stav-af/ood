import os
import torch

from torch.utils.data import DataLoader, ConcatDataset, random_split
from torchvision import datasets, transforms

from src.config import Config

cfg = Config()

CLASS_COUNT = 106
HOLDOUT_COUNT = 10
TRAIN_CLASS_COUNT = CLASS_COUNT - HOLDOUT_COUNT

dataloader_kwargs = {
    "batch_size": cfg.batch_size,
    "shuffle": True,
    "num_workers": cfg.num_workers,
    "pin_memory": True,
    "persistent_workers": cfg.num_workers > 0,
}


def filter_func_factory(n_splits=2):
    filter_funcs = []

    for i in range(n_splits):
        start = i * TRAIN_CLASS_COUNT // n_splits
        end = (i + 1) * TRAIN_CLASS_COUNT // n_splits

        f = lambda y, start=start, end=end: (y >= start) & (y < end)
        f.start = start
        f.end = end

        filter_funcs.append(f)

    return filter_funcs


class ClassFilteredDataLoader:
    def __init__(self, loader: DataLoader, discriminator_func, num_classes):
        self.loader = loader
        self.discriminator_func = discriminator_func
        self.num_classes = num_classes

    def __iter__(self):
        for x, y in self.loader:
            mask = (
                (y < TRAIN_CLASS_COUNT)
                & ~self.discriminator_func(y)
            )

            if mask.any():
                x, y = x[mask], y[mask]

                f = self.discriminator_func
                y = y - (f.end - f.start) * (y >= f.end)

                yield x, y

    def __len__(self):
        return len(self.loader)

    def __getattr__(self, name):
        return getattr(self.loader, name)


class RelabelledDataLoader:
    def __init__(self, loader: DataLoader, discriminator_func, num_classes):
        self.loader = loader
        self.discriminator_func = discriminator_func
        self.ood_label = num_classes
        self.num_classes = num_classes + 1

    def __iter__(self):
        for x, y in self.loader:
            mask = y < TRAIN_CLASS_COUNT
            x, y = x[mask], y[mask]

            if y.numel() == 0:
                continue

            f = self.discriminator_func
            mask = f(y)

            y = y - (f.end - f.start) * (y >= f.end)
            y = torch.where(mask, self.ood_label, y)

            yield x, y

    def __len__(self):
        return len(self.loader)

    def __getattr__(self, name):
        return getattr(self.loader, name)


class HoldoutDataLoader:
    def __init__(self, loader: DataLoader, num_classes):
        self.loader = loader
        self.ood_label = num_classes
        self.num_classes = num_classes + 1

    def __iter__(self):
        for x, y in self.loader:
            mask = y >= TRAIN_CLASS_COUNT

            if mask.any():
                yield x[mask], torch.full_like(y[mask], self.ood_label)

    def __len__(self):
        return len(self.loader)

    def __getattr__(self, name):
        return getattr(self.loader, name)


def get_marine(root="./data", test_ratio=0.2):
    # TODO: this probably needs looking at, cifar100 transforms wont necessarily work
    stats_tf = transforms.Compose([
        transforms.Resize(224),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
    ])

    dirs = [
        os.path.join(root, d)
        for d in sorted(os.listdir(root))
    ]

    dataset = ConcatDataset([
        datasets.ImageFolder(
            root=d,
            transform=stats_tf,
            allow_empty=True,
        )
        for d in dirs
    ])

    train_size = int((1 - test_ratio) * len(dataset))
    test_size = len(dataset) - train_size

    train_ds, test_ds = random_split(
        dataset,
        [train_size, test_size],
        generator=torch.Generator().manual_seed(42),
    )

    return (
        DataLoader(train_ds, **dataloader_kwargs),
        DataLoader(
            test_ds,
            **{**dataloader_kwargs, "shuffle": False},
        ),
    )


def get_base(root="./data"):
    return get_marine(
        root=root,
        test_ratio=0.2,
    )