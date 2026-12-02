import os
import random

import torch

from torch.utils.data import Dataset, DataLoader, ConcatDataset, Subset   # random_split
from torchvision import transforms   # datasets 
from collections import defaultdict
from PIL import Image

# from tqdm import tqdm   #for old _get_mean_std

from src.config import Config
cfg = Config()


dataloader_kwargs = {
    "batch_size": cfg.batch_size,
    "shuffle": True,
    "num_workers": cfg.num_workers,
    "pin_memory": True,
    "persistent_workers": (cfg.num_workers > 0),
}



# --- NOT USED (old ImageNet dustbin filter; the dustbin is now the 'bad' folder in get_ood) ---
# class FilterByClassIdx(Dataset):
#     def __init__(self, base_ds, excluded_idxs, k=10_000):
#         print("initializing filtered imagenet")
#         self.base_ds = base_ds
#         self.excluded = set(excluded_idxs)
#         self.ood_label = 100

#         counts = defaultdict(int)
#         self.keep_indices = []

#         keep_classes = set(base_ds.targets) - self.excluded

#         for i, y in enumerate(base_ds.targets):
#             if y in self.excluded:
#                 continue
#             if counts[y] < k:
#                 counts[y] += 1
#                 self.keep_indices.append(i)
            
#                 if all(counts[y] >= k for y in keep_classes):
#                     break
        
#         print("initialized filtered imagenet")

#     def __len__(self):
#         return len(self.keep_indices)

#     def __getitem__(self, idx):
#         x, _ = self.base_ds[self.keep_indices[idx]]
#         return x, self.ood_label



# --- NOT USED (old CIFAR/ImageNet transforms; see _marine_transform) ---
# def _get_transforms(mean, std):
#     train_tf = transforms.Compose([
#         transforms.Resize(224),
#         transforms.RandomCrop(224, padding=8),
#         transforms.RandomHorizontalFlip(),
#         transforms.ToTensor(),
#         transforms.Normalize(mean, std),
#     ])

#     test_tf = transforms.Compose([
#         transforms.Resize(224),
#         transforms.CenterCrop(224),
#         transforms.ToTensor(),
#         transforms.Normalize(mean, std),
#     ])

#     return train_tf, test_tf

# --- NOT USED (old CIFAR/ImageNet mean/std; mean/std now come from config.py) ---
# def _get_mean_std(ds):
#     # for testing
#     return [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

#     print("calculating stats")
#     # assert torch.cuda.is_available(), "No cuda!"
#     channel_sum = torch.zeros(3)
#     channel_sq_sum = torch.zeros(3)
#     n_pixels = 0

#     for x, _ in tqdm(ds):
#         b, c, h, w = x.shape
#         pixels = b * h * w
#         channel_sum += x.sum(dim=(0, 2, 3))
#         channel_sq_sum += x.square().sum(dim=(0, 2, 3))
#         n_pixels += pixels

#     mean = (channel_sum / n_pixels).tolist()
#     std = (channel_sq_sum / n_pixels - torch.tensor(mean) ** 2).sqrt().tolist()

#     print("calculated stats")
#     return mean, std


def _year_dir(year):
    year_dir = os.path.join(cfg.data_root, str(year))
    nested = os.path.join(year_dir, str(year))   # zips that unzip to 2009/2009/<class>
    if os.path.isdir(nested):
        year_dir = nested
    if not os.path.isdir(year_dir):
        raise FileNotFoundError(f"Year folder not found: {year_dir}")
    return year_dir


def _pngs(folder):
    return [os.path.join(folder, f) for f in sorted(os.listdir(folder)) if f.lower().endswith(".png")]


def _class_files(years):
    """{class name: [image paths]} for the given years, without the noise classes (incl. 'bad')."""
    files = defaultdict(list)
    for year in years:
        year_dir = _year_dir(year)
        for cls in sorted(os.listdir(year_dir)):
            cls_dir = os.path.join(year_dir, cls)
            if cls in cfg.noise_classes or not os.path.isdir(cls_dir):
                continue
            files[cls] += _pngs(cls_dir)
    return files


def get_classes():
    """One fixed class list, taken from the TRAIN years, so a label means the same species in every year."""
    files = _class_files(cfg.years)
    for c in cfg.must_include:
        if c not in files:
            raise ValueError(f"{c} not found in the train years {cfg.years}")
    others = sorted((c for c in files if c not in cfg.must_include),
                    key=lambda c: len(files[c]), reverse=True)
    if cfg.max_classes:
        others = others[:max(cfg.max_classes - len(cfg.must_include), 0)]
    return sorted(list(cfg.must_include) + others)


class MarineDataset(Dataset):
    def __init__(self, items, transform):
        self.items = items            # list of (path, label)
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img), label


def _marine_transform():
    return transforms.Compose([
        transforms.Resize((cfg.img_size, cfg.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(cfg.mean, cfg.std),
    ])


def get_marine(years, test_ratio=0.2):
    """Train/test DataLoaders for the given years, split 80/20 within each class."""
    classes = get_classes()
    _check_labels(classes)

    files = _class_files(years)
    rng = random.Random(cfg.seed)
    train_items, test_items = [], []

    for label, cls in enumerate(classes):
        paths = list(files.get(cls, []))   # a class missing from these years is skipped
        rng.shuffle(paths)
        if cfg.per_class:
            paths = paths[:cfg.per_class]
        cut = int(len(paths) * (1 - test_ratio))
        train_items += [(p, label) for p in paths[:cut]]
        test_items += [(p, label) for p in paths[cut:]]

    print(f"years {years}: {len(classes)} classes, {len(train_items)} train, {len(test_items)} test")

    tf = _marine_transform()
    train_loader = DataLoader(MarineDataset(train_items, tf), **dataloader_kwargs)
    test_loader = DataLoader(MarineDataset(test_items, tf), **dataloader_kwargs)
    return train_loader, test_loader


def _check_labels(classes):
    """Species get labels 0..N-1, the dustbin ('bad') gets N, so the model needs N+1 outputs."""
    n = len(classes)
    if cfg.num_classes != n + 1 or cfg.ood_label != n:
        raise ValueError(
            f"Using {n} species + 1 dustbin class. "
            f"Set num_classes = {n + 1} and ood_label = {n} in config.py"
        )


def get_ood(test_ratio=0.2):
    """The 'bad' images (no plankton) from the train years, all labelled as the dustbin class."""
    print(f"Getting OOD class '{cfg.ood_class}'")
    classes = get_classes()
    _check_labels(classes)

    paths = []
    for year in cfg.years:
        folder = os.path.join(_year_dir(year), cfg.ood_class)
        if os.path.isdir(folder):
            paths += _pngs(folder)
    if not paths:
        raise FileNotFoundError(f"No '{cfg.ood_class}' images found in years {cfg.years}")

    random.Random(cfg.seed).shuffle(paths)
    if cfg.per_class:
        paths = paths[:cfg.per_class * len(classes) // 4]   # enough for a 20% OOD mix
    cut = int(len(paths) * (1 - test_ratio))
    train_items = [(p, cfg.ood_label) for p in paths[:cut]]
    test_items = [(p, cfg.ood_label) for p in paths[cut:]]
    print(f"'{cfg.ood_class}': {len(train_items)} train, {len(test_items)} test")

    tf = _marine_transform()
    return (DataLoader(MarineDataset(train_items, tf), **dataloader_kwargs),
            DataLoader(MarineDataset(test_items, tf), **dataloader_kwargs))


def get_base():
    print("Getting in-distribution years")
    return get_marine(cfg.years)



def mix_datasets(a: DataLoader, b: DataLoader, p=0.2, total_size=None, seed=0):
    assert 0.0 <= p <= 1.0

    a, b = a.dataset, b.dataset

    if total_size is None:
        if p == 0:
            total_size = len(a)
        elif p == 1:
            total_size = len(b)
        else:
            total_size = min(int(len(a) / (1 - p)), int(len(b) / p))

    n_b = int(round(total_size * p))
    n_a = total_size - n_b

    if n_a > len(a) or n_b > len(b):
        raise ValueError(
            f"Requested n_a={n_a}, n_b={n_b}, but len(a)={len(a)}, len(b)={len(b)}"
        )

    g = torch.Generator().manual_seed(seed)
    idx_a = torch.randperm(len(a), generator=g)[:n_a].tolist()
    idx_b = torch.randperm(len(b), generator=g)[:n_b].tolist()

    mixed = ConcatDataset([
        Subset(a, idx_a),
        Subset(b, idx_b),
    ])

    return DataLoader(mixed, **dataloader_kwargs)

def get_mixed_dataset():
    base_train, base_test = get_base()
    ood_train, ood_test = get_ood()

    mix_train = mix_datasets(base_train, ood_train)
    mix_test = mix_datasets(base_test, ood_test)

    return mix_train, mix_test


def stratified_subset(loader: DataLoader, n=100, seed=0):
    ds = loader.dataset
    n = min(n, len(ds))

    g = torch.Generator().manual_seed(seed)
    edges = torch.linspace(0, len(ds), n + 1).long()

    indices = [
        torch.randint(int(edges[i]), int(edges[i + 1]), (1,), generator=g).item()
        for i in range(n)
    ]

    return DataLoader(
        Subset(ds, indices),
        batch_size=loader.batch_size,
        shuffle=False,
        num_workers=loader.num_workers,
        pin_memory=loader.pin_memory,
    )