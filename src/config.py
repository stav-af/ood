from dataclasses import dataclass

@dataclass(frozen=True)
class Config:
    # data
    data_root: str = "./data"
    imagenet_root: str = "./data/imagenet"
    num_workers: int = 8
    batch_size: int = 64
    image_size: int = 224
    # used by the data transforms (ImageNet stats)
    norm_mean: tuple[float, ...] = (0.485, 0.456, 0.406)
    norm_std: tuple[float, ...] = (0.229, 0.224, 0.225)

    #pretraining
    pretrain_epochs: int = 12

    #training
    epochs: int = 60
    save_every: int = 1
    lr: float = 3e-4
    wd: float = 0.05
    ood_mix: float = 0.2
    train_label_smoothing: float = 0.1
    val_label_smoothing: float = 0.01

    # per-phase overrides of lr, wd and train_label_smoothing
    # (None: use the shared value above; see src/utils/phase.py)
    lr_pretrain: float | None = None
    lr_train: float | None = None
    wd_pretrain: float | None = None
    wd_train: float | None = None
    train_label_smoothing_pretrain: float | None = None
    train_label_smoothing_train: float | None = None

    # precision (training and validation, not measure)
    precision: str = "auto"
    precision_pretrain: str | None = None  # None: use precision
    precision_train: str | None = None  # None: use precision
    gradient_scaling: bool | None = None  # None: on only for fp16

    # model
    model: str = "vit_base_patch16_224"
    num_classes: int = 101
    ood_label: int = 100

    # system
    device: str = "auto"

    # runs (folder layout: see src/utils/naming.py)
    runs_dir: str = "runs"
    run_name: str | None = None  # fine-tune run, inside the pretrain run; None: built from junk fraction and seeds
    init_from: str | None = None  # pretrain run folder; None: built from pretrain epochs and pretrain seed
    overwrite: bool = False  # replace a run that has different settings, or force a rerun

    # seeds (None: see get_seed in src/utils/seed.py)
    seed: int | None = None  # sets all four below
    data_seed: int | None = None
    pretrain_seed: int | None = None
    train_seed: int | None = None  # fine-tuning only
    rex_seed: int | None = None

    # misc
    test_size: int = 100

    # measure (ReX)
    rex_threshold: float = 0.5
    rex_batch_size: int = 128  # speed only: results are the same for any batch size
    # value hidden pixels are set to, on the normalised tensor (0 = the mean colour)
    rex_mask_value: float = 0
    results_name: str | None = None  # None: built from the measure settings, e.g. n100-t0.5-r0
