from dataclasses import dataclass

def setting(default, *, phase=(), recorded=(), derived=None):
    """Helper function for config fields
    phase: pretrain, train, measure
    recorded: saved or not
    derived: handled in code instead
    """

    return field(default=default, metadata={"phase":phase, "recorded":recorded, "derived":dervied})

FULL_TRAIN = ("pretrain","train")
PRETRAIN = ("pretrain")
TRAIN = ("train")
MEASURE = ("measure")
@dataclass(frozen=True)
class Config:
    # data: names from the registries in src/data.py
    dataset: str = "cifar100"
    junk: str = "imagenet"  # "none": the control arm, fine-tuned on the base dataset only
    junk_measure: str | None = None  # junk mixed into measure's images; None: the run's own junk
    data_root: str = "./data"
    imagenet_root: str = "./data/imagenet"
    num_workers: int = 8
    batch_size: int = 64
    # None: filled from the dataset by resolve_config in src/data.py
    image_size: int | None = None
    norm_mean: tuple[float, ...] | None = None  # normalisation the data is loaded with
    norm_std: tuple[float, ...] | None = None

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
    # None: filled from the dataset (its classes + 1 junk class; junk is the last)
    num_classes: int | None = None
    ood_label: int | None = None

    # system
    device: str = "auto"

    # profiling (see src/utils/profiling.py); doesn't change results
    profile: str = "none"  # none, timers or torch
    profile_steps: int = 20  # torch: training steps, or measure images, to record

    # runs (folder layout: see src/utils/naming.py)
    runs_dir: str = "runs"
    run_name: str | None = None  # fine-tune run, inside the pretrain run; None: built from junk source, fraction and seeds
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
    rex_workers: int = 1  # processes measure splits its images across; speed only
    # value hidden pixels are set to, on the normalised tensor (0 = the mean colour)
    rex_mask_value: float = 0
    results_name: str | None = None  # None: built from the measure settings, e.g. n100-t0.5-r0

    @property
    def measure_junk(self):
        """The junk mixed into measure's images: --junk-measure, or the run's own junk."""
        return self.junk_measure or self.junk
