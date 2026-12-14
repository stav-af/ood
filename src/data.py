import torch

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from torch.utils.data import Dataset, DataLoader, ConcatDataset, Subset
from torchvision import datasets, transforms
from collections import defaultdict

from tqdm import tqdm

from src.config import Config, apply_overrides
from src.utils.seed import make_generator

IN_CIFAR_CLASSES = [
    0, 1, 2, 3, 4, 5, 6, 107, 118, 119, 120, 121, 122, 124, 147, 148, 150,
    25, 26, 28, 29, 30, 31, 33, 34, 35, 36, 37,
    39, 40, 41, 42, 43, 44, 45, 46, 47, 48,
    49, 50,
    52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68,
    70, 71, 72, 73, 74, 75, 76, 77, 78, 79,
    300, 301, 302, 303, 304, 305, 306, 307,
    308, 309, 310, 311, 312, 314, 315, 319, 320,
    321, 322, 323, 324, 325, 326,
    333, 334, 337, 360, 361,
    269, 270, 271, 272, 273, 274, 275,
    277, 278, 279, 280,
    286, 288, 291, 292, 293,
    365, 366, 367,
    385, 386,
    80, 81, 82, 83, 84, 85, 86,
    127, 128, 129, 130,
    144, 145, 146,
    429, 430, 444, 487, 504, 610, 620, 621, 673,
    717, 779, 805, 829, 846, 847, 851, 866, 923, 968
]

def _dataloader_kwargs(cfg: Config, seed):
    return {
        "batch_size": cfg.batch_size,
        "shuffle": True,
        "num_workers": cfg.num_workers,
        "pin_memory": True,
        # new workers each epoch, seeded from the generator below: restoring the
        # generator then restores the augmentations too, so a resumed run matches
        # an uninterrupted one. Persistent workers carry their random state
        # across epochs, where it can't be saved.
        "persistent_workers": False,
        # a new generator for each loader, so its shuffle order (and the seeds
        # PyTorch gives its workers) don't depend on other uses of randomness
        "generator": make_generator(seed),
    }



class FilterByClassIdx(Dataset):
    def __init__(self, cfg: Config, base_ds, excluded_idxs, k=10_000):
        print("initializing filtered imagenet")
        self.base_ds = base_ds
        self.excluded = set(excluded_idxs)
        self.ood_label = cfg.ood_label

        counts = defaultdict(int)
        self.keep_indices = []

        keep_classes = set(base_ds.targets) - self.excluded

        for i, y in enumerate(base_ds.targets):
            if y in self.excluded:
                continue
            if counts[y] < k:
                counts[y] += 1
                self.keep_indices.append(i)
            
                if all(counts[y] >= k for y in keep_classes):
                    break
        
        print("initialized filtered imagenet")

    def __len__(self):
        return len(self.keep_indices)

    def __getitem__(self, idx):
        x, _ = self.base_ds[self.keep_indices[idx]]
        return x, self.ood_label



def _get_transforms(cfg: Config, mean, std):
    # augmentation comes from the dataset's spec (CIFAR: padding 8 and flips;
    # MNIST: padding 2, no flips, since a mirrored digit is a different shape)
    spec = DATASETS[cfg.dataset].spec
    train_tf = transforms.Compose([
        transforms.Resize(cfg.image_size),
        transforms.RandomCrop(cfg.image_size, padding=spec.crop_padding),
        *([transforms.RandomHorizontalFlip()] if spec.flip else []),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    test_tf = transforms.Compose([
        transforms.Resize(cfg.image_size),
        transforms.CenterCrop(cfg.image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    return train_tf, test_tf

def _get_mean_std(cfg: Config, ds):
    # UNUSED: returns cfg.norm_mean / cfg.norm_std straight away, so the code
    # below (computing the stats from ds) never runs. Kept until Stav confirms
    # which stats to use; see the stats loader in get_base.

    # for testing
    return cfg.norm_mean, cfg.norm_std

    print("calculating stats")
    # assert torch.cuda.is_available(), "No cuda!"
    channel_sum = torch.zeros(3)
    channel_sq_sum = torch.zeros(3)
    n_pixels = 0

    for x, _ in tqdm(ds):
        b, c, h, w = x.shape
        pixels = b * h * w
        channel_sum += x.sum(dim=(0, 2, 3))
        channel_sq_sum += x.square().sum(dim=(0, 2, 3))
        n_pixels += pixels

    mean = (channel_sum / n_pixels).tolist()
    std = (channel_sq_sum / n_pixels - torch.tensor(mean) ** 2).sqrt().tolist()

    print("calculated stats")
    return mean, std


# ---------------------------------------------------------------------------
# Registries
#
# DATASETS: name -> DatasetEntry(spec, build). build(cfg) returns the clean
#   (train, test) datasets. The spec holds the dataset's fixed facts, so the
#   config can be resolved without touching the disk.
# JUNK: name -> JunkEntry(build, datasets). build(cfg, base_train, base_test)
#   returns (base_train, base_test, junk_train, junk_test), with every junk
#   image labelled cfg.ood_label ("none": junk_train and junk_test are None). Taking the base sets lets junk be either a
#   second dataset (imagenet: base returned unchanged) or a rule that moves
#   some base images into junk (Stav's marine branch).
#
# Builders return Datasets; loaders are made in one place, make_loader.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DatasetSpec:
    num_classes: int  # real classes, not counting junk
    channels: int
    image_size: int
    mean: tuple[float, ...]  # normalisation the data is loaded with
    std: tuple[float, ...]
    crop_padding: int = 8  # training augmentation: random crop after this much padding
    flip: bool = True  # training augmentation: random horizontal flips


@dataclass(frozen=True)
class DatasetEntry:
    spec: DatasetSpec
    build: Callable  # (cfg) -> (train_ds, test_ds)
    # Config defaults for this dataset, by setting name ("epochs.train", as the
    # flags); flags given on the command line win
    preset: dict = field(default_factory=dict)


@dataclass(frozen=True)
class JunkEntry:
    build: Callable  # (cfg, base_train, base_test) -> (base_train, base_test, junk_train, junk_test)
    datasets: tuple[str, ...] | None = None  # base datasets it works with; None: any


def make_loader(cfg: Config, ds, seed):
    """A loader over ds. seed fixes its shuffle order and its workers' random augmentations."""
    return DataLoader(ds, **_dataloader_kwargs(cfg, seed))


def _missing(what, root, error):
    return FileNotFoundError(
        f"{what} not found in {root} ({error}). "
        "Download it there, or point --data-root / --imagenet-root at it."
    )


def build_cifar100(cfg: Config):
    data_root = f"{cfg.data_root}/cifar"

    print("Loading CIFAR")

    # UNUSED: stats_train_ds and loader below only feed _get_mean_std, which
    # ignores them and returns cfg.norm_mean / cfg.norm_std. If removed, keep
    # the try/except: it is also the check that CIFAR is installed.
    stats_tf = transforms.Compose([transforms.ToTensor()])

    try:
        stats_train_ds = datasets.CIFAR100(
            root=data_root, train=True, download=False, transform=stats_tf
        )
    except RuntimeError as error:
        raise _missing("CIFAR-100", data_root, error) from error

    loader = make_loader(cfg, stats_train_ds, cfg.data_seed)

    mean, std = _get_mean_std(cfg, loader)
    train_tf, test_tf = _get_transforms(cfg, mean, std)

    train_ds = datasets.CIFAR100(root=data_root, train=True, download=True, transform=train_tf)
    test_ds = datasets.CIFAR100(root=data_root, train=False, download=True, transform=test_tf)

    return train_ds, test_ds


def imagenet_junk(cfg: Config, base_train, base_test, excluded_idxs=IN_CIFAR_CLASSES):
    """ImageNet images outside CIFAR-like classes, as junk. The base sets are unchanged."""
    imagenet_root = cfg.imagenet_root

    print("Getting ImageNet")

    # UNUSED: stats_tf, stats_train_base and stats_train_ds below were for
    # computing ImageNet stats, which are no longer computed (mean, std come
    # from cfg). Building stats_train_ds still filters all ImageNet train labels,
    # which is slow. If removed, keep the try/except: it is also the check that
    # ImageNet is installed.
    stats_tf = transforms.Compose([
        transforms.Resize(cfg.image_size),
        transforms.CenterCrop(cfg.image_size),
        transforms.ToTensor()
    ])

    try:
        stats_train_base = datasets.ImageNet(root=imagenet_root, split="train", transform=stats_tf)
    except (RuntimeError, FileNotFoundError) as error:
        raise _missing("ImageNet", imagenet_root, error) from error

    print("filtering imagenet")
    stats_train_ds = make_loader(cfg, FilterByClassIdx(cfg, stats_train_base, excluded_idxs),
                                 cfg.data_seed)

    # mean, std = _get_mean_std(stats_train_ds)
    mean, std = cfg.norm_mean, cfg.norm_std

    train_tf, test_tf = _get_transforms(cfg, mean, std)

    train_base = datasets.ImageNet(root=imagenet_root, split="train", transform=train_tf)
    val_base   = datasets.ImageNet(root=imagenet_root, split="val",   transform=test_tf)

    junk_train = FilterByClassIdx(cfg, train_base, excluded_idxs)
    junk_test = FilterByClassIdx(cfg, val_base, excluded_idxs)

    return base_train, base_test, junk_train, junk_test


class Relabel(Dataset):
    """Every image of base_ds, with the label replaced by label."""

    def __init__(self, base_ds, label):
        self.base_ds = base_ds
        self.label = label

    def __len__(self):
        return len(self.base_ds)

    def __getitem__(self, idx):
        x, _ = self.base_ds[idx]
        return x, self.label


def build_mnist(cfg: Config):
    data_root = f"{cfg.data_root}/mnist"
    print("Loading MNIST")
    train_tf, test_tf = _get_transforms(cfg, cfg.norm_mean, cfg.norm_std)
    train_ds = datasets.MNIST(root=data_root, train=True, download=True, transform=train_tf)
    test_ds = datasets.MNIST(root=data_root, train=False, download=True, transform=test_tf)
    return train_ds, test_ds


def fashion_junk(cfg: Config, base_train, base_test):
    """Every FashionMNIST image, labelled as junk. The base sets are unchanged."""
    data_root = f"{cfg.data_root}/fashion_mnist"
    print("Loading FashionMNIST")
    # loaded like the base dataset: same size, normalisation and augmentation
    train_tf, test_tf = _get_transforms(cfg, cfg.norm_mean, cfg.norm_std)
    junk_train = datasets.FashionMNIST(root=data_root, train=True, download=True, transform=train_tf)
    junk_test = datasets.FashionMNIST(root=data_root, train=False, download=True, transform=test_tf)
    return base_train, base_test, Relabel(junk_train, cfg.ood_label), Relabel(junk_test, cfg.ood_label)


def no_junk(cfg: Config, base_train, base_test):
    """No junk: the control arm. The base sets are unchanged and there are no junk sets."""
    return base_train, base_test, None, None


DATASETS = {
    "cifar100": DatasetEntry(
        # normalised with ImageNet stats, as before (see _get_mean_std)
        spec=DatasetSpec(num_classes=100, channels=3, image_size=224,
                         mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        build=build_cifar100,
        preset={"junk": "imagenet", "model": "vit_base_patch16_224"},
    ),
    "mnist": DatasetEntry(
        # unnormalised (mean 0, std 1), so ReX's mask value 0 is black: hiding
        # a pixel erases ink. --norm-mean 0.1307 --norm-std 0.3081 normalises.
        spec=DatasetSpec(num_classes=10, channels=1, image_size=28,
                         mean=(0.0,), std=(1.0,), crop_padding=2, flip=False),
        build=build_mnist,
        preset={"junk": "fashion", "model": "mnist_mlp", "epochs.pretrain": 3, "epochs.train": 10},
    ),
    "cifar100_32": DatasetEntry(
    spec=DatasetSpec(num_classes=100, channels=3, image_size=32,
                     mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), crop_padding=4),
    build=build_cifar100,
    preset={"junk": "imagenet", "model": "small_vit"},
),
}

JUNK = {
    # the control arm: the model keeps its junk output, but no image is labelled junk
    "none": JunkEntry(build=no_junk),
    # excluded classes are CIFAR-like ImageNet classes, so only for CIFAR-100
    "imagenet": JunkEntry(build=imagenet_junk, datasets=("cifar100","cifar100_32")),
    "fashion": JunkEntry(build=fashion_junk, datasets=("mnist",)),
}


def resolve_config(cfg: Config):
    """Check the dataset and junk names, and fill the settings the dataset decides.

    Fields left as None are filled from the dataset's spec: num_classes (its
    classes plus the junk class), ood_label (the junk class: the last one),
    image_size, norm_mean and norm_std; and junk_measure from junk (measure
    explains the run's own mix). Safe to call more than once.
    """
    if cfg.dataset not in DATASETS:
        raise ValueError(f"unknown dataset {cfg.dataset!r}; choose from {', '.join(DATASETS)}")
    for flag, junk in (("--junk", cfg.junk), ("--junk-measure", cfg.junk_measure)):
        if junk is None:
            continue
        if junk not in JUNK:
            raise ValueError(f"unknown {flag} {junk!r}; choose from {', '.join(JUNK)}")
        allowed = JUNK[junk].datasets
        if allowed is not None and cfg.dataset not in allowed:
            raise ValueError(f"{flag} {junk!r} only works with dataset {', '.join(allowed)}, "
                             f"not {cfg.dataset!r}")

    spec = DATASETS[cfg.dataset].spec
    for name in ("norm_mean", "norm_std"):
        value = getattr(cfg, name)
        if value is not None and len(value) != spec.channels:
            raise ValueError(f"{name} needs {spec.channels} value(s) for {cfg.dataset} "
                             f"(one per channel), got {len(value)}")
    defaults = {
        "num_classes": spec.num_classes + 1,
        "ood_label": spec.num_classes,
        "image_size": spec.image_size,
        "norm_mean": spec.mean,
        "norm_std": spec.std,
        "junk_measure": cfg.junk,
    }
    return replace(cfg, **{name: value for name, value in defaults.items()
                           if getattr(cfg, name) is None})


def dataset_config(overrides=None):
    """The Config for overrides ({setting name: value}, e.g. {"dataset": "mnist"}).

    The Config defaults, then the dataset's preset, then overrides, then what the
    dataset decides (resolve_config). Every entry point builds its Config here,
    so none of them skips the preset.
    """
    overrides = dict(overrides or {})
    dataset = overrides.get("dataset", Config().dataset)
    # an unknown dataset gets no preset here, and resolve_config's clear error
    preset = DATASETS[dataset].preset if dataset in DATASETS else {}
    return resolve_config(apply_overrides(apply_overrides(Config(), preset), overrides))


def image_shape(cfg: Config):
    """(channels, height, width) of the images the model and ReX see."""
    channels = DATASETS[cfg.dataset].spec.channels
    return channels, cfg.image_size, cfg.image_size


def _base_sets(cfg: Config):
    return DATASETS[cfg.dataset].build(cfg)


def _junk_sets(cfg: Config, junk):
    base_train, base_test = _base_sets(cfg)
    return JUNK[junk].build(cfg, base_train, base_test)


def get_base(cfg: Config):
    """Loaders for the base dataset only (no junk): what pretraining sees."""
    base_train, base_test = _base_sets(cfg)
    seed = cfg.pretrain.seed
    return make_loader(cfg, base_train, seed), make_loader(cfg, base_test, seed)


def get_junk(cfg: Config):
    """The junk (train, test) datasets on their own, e.g. for sample.py."""
    _, _, junk_train, junk_test = _junk_sets(cfg, cfg.junk)
    if junk_train is None:
        raise ValueError(f"--junk {cfg.junk} has no junk images; pass a junk source")
    return junk_train, junk_test


def mix_datasets(a, b, p=0.2, total_size=None, seed=0):
    """A dataset of a random p share of b mixed into a. seed picks the images."""
    assert 0.0 <= p <= 1.0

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

    return ConcatDataset([
        Subset(a, idx_a),
        Subset(b, idx_b),
    ])


def _mix(cfg: Config, base, junk, loader_seed):
    """A loader over base with junk mixed in (--junk-fraction, picked by the data seed)."""
    if junk is not None:  # --junk none: the base images alone
        base = mix_datasets(base, junk, p=cfg.ood_mix, seed=cfg.data_seed)
    return make_loader(cfg, base, loader_seed)


def get_train_mix(cfg: Config):
    """(train, validation) loaders for train runs: the base dataset with --junk mixed in."""
    base_train, base_test, junk_train, junk_test = _junk_sets(cfg, cfg.junk)
    seed = cfg.train.seed
    return _mix(cfg, base_train, junk_train, seed), _mix(cfg, base_test, junk_test, seed)


def get_measure_mix(cfg: Config):
    """The test loader measure picks its images from: the base test set with
    cfg.junk_measure mixed in (--junk-measure, or the run's own junk).

    The images depend only on the dataset, measure junk, --junk-fraction and
    data seed, so a control run measured with --junk-measure fashion gets the
    same images, in the same order, as the fashion run.
    """
    _, base_test, _, junk_test = _junk_sets(cfg, cfg.junk_measure)
    # measure never iterates this loader, only picks images from its dataset
    # (stratified_subset), so its shuffle seed doesn't matter
    return _mix(cfg, base_test, junk_test, cfg.data_seed)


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
        generator=make_generator(seed),
        num_workers=loader.num_workers,
        pin_memory=loader.pin_memory,
    )
