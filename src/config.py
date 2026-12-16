from dataclasses import dataclass

@dataclass(frozen=True)
class Config:
    # data
    data_root: str = "/home/fiaz/data/whoi"   # one folder per year inside
    # imagenet_root: str = "./imagenet"   # NOT USED
    num_workers: int = 0
    batch_size: int = 64

    # data selection
    years: tuple = (2009,)# in-distribution (train) years
    # ood_years: tuple = (2013,)   # 2009- 2012 vs 2013 
    noise_classes: tuple = ("bad", "bubble", "bead")
    must_include: tuple = ("Tontonia_gracillima",)   # always used, plus the most common others
    ood_class: str = "bad"    # images with no plankton, used as the dustbin (OOD) class
    max_classes: int = 6      # total classes: must_include + the most common others (0 = all)
    per_class: int = 1      # at most N images per class per set of years (0 = all)
    img_size: int = 64
    mean: tuple = (0.485, 0.456, 0.406)
    std: tuple = (0.229, 0.224, 0.225)

    # class spliting
    n_holdout: int = 10  # real plankton classes never seen in training (the "new" group N)
    n_splits: int = 2  # number of classifiers
    stage1_epochs: int = 1 # lower this (e.g. 1 or 2) for a quick test
    bad_classes: tuple = ("bad", "detritus", "mix")    # exact folder names on disk
    # fraction of each bad class used as "new" examples in stage 2; the rest is test-only
    bad_exposure: tuple = (("bad", 0.5), ("detritus", 0.5), ("mix", 0.0))

    # training
    epochs: int = 1
    save_every: int = 1
    lr: float = 3e-4
    wd: float = 0.05

    # model
    model: str = "resnet18"
    num_classes: int = 7 # 6 species + 1 dustbin
    ood_label: int = 6  #number of species (last label is dustbin)

    # misc
    seed: int = 42
    test_size: int = 10