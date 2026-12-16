import os
import torch

from torch.utils.data import DataLoader, ConcatDataset, Subset
from torchvision import datasets, transforms

from src.config import Config
from src.registry import get_registry

cfg = Config()
reg = get_registry()

TRAIN_CLASS_COUNT = reg["n_train"]

dataloader_kwargs = {
    "batch_size": cfg.batch_size,
    "shuffle": True,
    "num_workers": cfg.num_workers,
    "pin_memory": True,
    "persistent_workers": cfg.num_workers > 0,
}


#class slices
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


#loaders
class ClassFilteredDataLoader:
    """Stage 1: keep only this classifier's KNOWN classes, relabelled 0..n_known-1."""

    def __init__(self, loader: DataLoader, discriminator_func, num_classes):
        self.loader = loader
        self.discriminator_func = discriminator_func
        self.num_classes = num_classes

    def __iter__(self):
        f = self.discriminator_func
        for x, y in self.loader:
            mask = (y < TRAIN_CLASS_COUNT) & ~f(y)
            if mask.any():
                x, y = x[mask], y[mask]
                y = y - (f.end - f.start) * (y >= f.end)
                yield x, y

    def __len__(self):
        return len(self.loader)

    def __getattr__(self, name):
        return getattr(self.loader, name)


class RelabelledDataLoader:
    """Stage 2: known classes -> 0..n_known-1, everything else
    (this classifier's slice AND any bad image) -> the single "new" label."""

    def __init__(self, loader: DataLoader, discriminator_func, num_classes):
        self.loader = loader
        self.discriminator_func = discriminator_func
        self.ood_label = num_classes
        self.num_classes = num_classes + 1

    def __iter__(self):
        f = self.discriminator_func
        for x, y in self.loader:
            is_new = f(y) | (y >= TRAIN_CLASS_COUNT)
            y = y - (f.end - f.start) * (y >= f.end)
            y = torch.where(is_new, torch.full_like(y, self.ood_label), y)
            yield x, y

    def __len__(self):
        return len(self.loader)

    def __getattr__(self, name):
        return getattr(self.loader, name)


#datasets
class FixedImageFolder(datasets.ImageFolder):
    """ImageFolder that always uses the global class->index map.
    Class folders missing in a given year are skipped instead of shifting labels."""

    def __init__(self, root, class_to_idx, **kw):
        self._c2i = class_to_idx
        super().__init__(root, **kw)

    def find_classes(self, directory):
        return list(self._c2i), self._c2i


def make_loader(ds, shuffle):
    return DataLoader(ds, **{**dataloader_kwargs, "shuffle": shuffle})


def get_splits(test_ratio=0.2):
    order = reg["order"]
    c2i = {n: i for i, n in enumerate(order)}

    tf = transforms.Compose([
        transforms.Resize(224),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(cfg.mean, cfg.std),   # remove this line if you don't want normalisation
    ])

    ds = ConcatDataset([
        FixedImageFolder(os.path.join(cfg.data_root, str(y)), c2i,
                         transform=tf, allow_empty=True)
        for y in cfg.years
    ])
    t = torch.tensor([x for d in ds.datasets for x in d.targets])

    g = torch.Generator().manual_seed(cfg.seed)
    u = torch.rand(len(t), generator=g)            # one fixed random number per image

    n_tr, n_h = reg["n_train"], reg["n_hold"]
    is_train = t < n_tr
    is_hold = (t >= n_tr) & (t < n_tr + n_h)
    is_bad = t >= n_tr + n_h

    frac = torch.zeros(len(order))
    for name, f in cfg.bad_exposure:
        if name in order:
            frac[order.index(name)] = f
    expo = is_bad & (u < frac[t])                  # bad images used as training "new"

    idx = lambda m: m.nonzero().squeeze(1).tolist()
    return {
        "train":    Subset(ds, idx(is_train & (u >= test_ratio))),
        "test":     Subset(ds, idx(is_train & (u < test_ratio))),
        "hold":     Subset(ds, idx(is_hold)),          # test only, never trained on
        "exposure": Subset(ds, idx(expo)),             # stage 2 "new" examples
        "bad":      Subset(ds, idx(is_bad & ~expo)),   # test only
    }