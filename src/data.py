import os
import torch
import os

from torch.utils.data import Dataset, DataLoader, ConcatDataset, Subset, random_split
from torchvision import datasets, transforms
from collections import defaultdict

from tqdm import tqdm

from src.config import Config
cfg = Config()


dataloader_kwargs = {
    "batch_size": cfg.batch_size,
    "shuffle": True,
    "num_workers": cfg.num_workers,
    "pin_memory": True,
    "persistent_workers": (cfg.num_workers > 0),
}


class FilterByFunc(Dataset):
    def __init__(self, base_ds, discriminator_func):
        self.base_ds = base_ds

        self.keep_indices = [
            i for i in range(len(base_ds))
            if not discriminator_func(base_ds[i][0])
        ]

    def __len__(self):
        return len(self.loader)

    def __getitem__(self, idx):
        return self.base_ds[self.keep_indices[idx]]


class OODByFunc(Dataset):
    def __init__(self, base_ds, discriminator_func, ood_label):
        self.base_ds = base_ds
        self.discriminator_func = discriminator_func
        self.ood_label = ood_label

    def __len__(self):
        return len(self.base_ds)

    def __getitem__(self, idx):
        x, y = self.base_ds[idx]

        if self.discriminator_func(x):
            y = self.ood_label

        return x, y


def get_marine(root, test_ratio=0.2):
    print("Getting ImageNet")
    stats_tf = transforms.Compose([
        transforms.Resize(224),
        transforms.CenterCrop(224),
        transforms.ToTensor()
    ])

    dataset = ConcatDataset([datasets.ImageFolder(root=d, transform=stats_tf) for d in os.listdir(root)])
    
    train_size = int((1 - test_ratio) * len(dataset))
    test_size = len(dataset) - train_size

    train_ds, test_ds = random_split(
        dataset,
        [train_size, test_size],
        generator=torch.Generator().manual_seed(42),
    )

    return (DataLoader(
        train_ds,
        **dataloader_kwargs,
    ),
    DataLoader(
        test_ds,
        **{**dataloader_kwargs, "shuffle": False},
    ))


def get_ood(root="./data", discriminator_func=None):
    train_ds, test_ds = get_marine(root, test_ratio=0.2)
    return OODByFunc(train_ds, discriminator_func), OODByFunc(test_ds, discriminator_func)


def get_base(root="./data", discriminator_func=None):
    train_ds, test_ds = get_marine(root, test_ratio=0.2)
    return FilterByFunc(train_ds, discriminator_func), FilterByFunc(test_ds, discriminator_func)
