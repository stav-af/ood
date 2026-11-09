from dataclasses import dataclass

@dataclass(frozen=True)
class Config:
    # data
    data_root: str = "./data"
    imagenet_root: str = "./imagenet"
    num_workers: int = 0
    batch_size: int = 64

    # training
    epochs: int = 3
    save_every: int = 1
    lr: float = 3e-4
    wd: float = 0.05

    # model
    model: str = "mnist_mlp"
    num_classes: int = 11
    ood_label: int = 10

    # misc
    seed: int = 42
    test_size: int = 100
