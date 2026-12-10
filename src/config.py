from dataclasses import dataclass, field, fields


def setting(default, *, phase=(), recorded=(), derived=None):
    """A Config field, tagged with what it decides. Every field must use this.

    phase:    the runs whose results it changes: "pretrain", "train" and/or
              "measure". The run check in src/utils/runs.py compares it, and
              refuses to reuse a run when it differs.
    recorded: the runs it is saved in without being compared: it says where or
              how fast, not what is produced.
    derived:  where code turns it into a compared value instead, for settings a
              tag can't describe (seeds, precision, per-phase overrides).
    None of the three: speed or naming only.
    """
    return field(default=default, metadata={"phase": phase, "recorded": recorded, "derived": derived})


# tag values. The trailing commas make them tuples: ("train") is just the string
# "train", and "train" in "pretrain" is True.
FULL_TRAIN = ("pretrain", "train")
PRETRAIN = ("pretrain",)
TRAIN = ("train",)
MEASURE = ("measure",)

OWN = ("own",)
PHASES = ("pretrain", "train")


@dataclass(frozen=True)
class PhaseConfig:
    epochs: int = setting(3, phase=OWN)
    seed: int = setting(42, phase=OWN)
    lr: float = setting(3e-4, phase=OWN)
    wd: float = setting(0.05, phase=OWN)
    label_smoothing: float = setting(0.1, phase=OWN)
    precision: str = setting("auto", phase=OWN)
    gradient_scaling: bool | None = setting(None, phase=OWN)
    save_every: int | None = setting(None, recorded=OWN)
    


@dataclass(frozen=True)
class Config:
    # data: names from the registries in src/data.py
    dataset: str = setting("cifar100", phase=FULL_TRAIN)
    # "none": the control arm, trained on the base dataset only
    junk: str = setting("imagenet", phase=TRAIN)
    # junk mixed into measure's images; None: the run's own junk
    junk_measure: str | None = setting(None, derived="measure_settings in src/utils/runs.py")
    data_root: str = setting("./data", recorded=FULL_TRAIN)
    imagenet_root: str = setting("./data/imagenet", recorded=TRAIN)
    # num_workers does change which random augmentations each image gets, but
    # the run check ignores it on purpose
    num_workers: int = setting(8, recorded=FULL_TRAIN)
    batch_size: int = setting(64, phase=FULL_TRAIN)
    # None: filled from the dataset by resolve_config in src/data.py
    image_size: int | None = setting(None, phase=FULL_TRAIN)
    norm_mean: tuple[float, ...] | None = setting(None, phase=FULL_TRAIN)  # normalisation the data is loaded with
    norm_std: tuple[float, ...] | None = setting(None, phase=FULL_TRAIN)

    #training
    ood_mix: float = setting(0.2, phase=TRAIN)
    
    val_label_smoothing: float = setting(0.01, recorded=FULL_TRAIN)

    # per-phase overrides of lr, wd and train_label_smoothing
    # (None: use the shared value above)

    # precision (training and validation, not measure); compared resolved,
    # because "auto" means fp16 on one machine and fp32 on another

    pretrain: PhaseConfig = setting(PhaseConfig(epochs=12, save_every=None))
    train: PhaseConfig = setting(PhaseConfig(epochs=12, save_every=1))

    # model
    model: str = setting("vit_base_patch16_224", phase=FULL_TRAIN)
    # None: filled from the dataset (its classes + 1 junk class; junk is the last)
    num_classes: int | None = setting(None, phase=FULL_TRAIN)
    ood_label: int | None = setting(None, phase=TRAIN)

    # system
    device: str = setting("auto", recorded=FULL_TRAIN)

    # profiling (see src/utils/profiling.py); doesn't change results
    profile: str = setting("none")  # none, timers or torch
    profile_steps: int = setting(20)  # torch: training steps, or measure images, to record

    # runs (folder layout: see src/utils/naming.py)
    runs_dir: str = setting("runs")
    # train run, inside the pretrain run; None: built from junk source, fraction and seeds
    run_name: str | None = setting(None)
    # pretrain run folder; None: built from pretrain epochs and pretrain seed
    init_from: str | None = setting(None)
    overwrite: bool = setting(False)  # replace a run that has different settings, or force a rerun

    # seeds (None: see get_seed in src/utils/seed.py)
    data_seed: int | None = setting(None, derived="get_seed in src/utils/seed.py")
    rex_seed: int | None = setting(None, derived="get_seed in src/utils/seed.py")

    # measure (ReX)
    test_size: int = setting(100, phase=MEASURE)  # saved as n_samples in measure.json
    rex_threshold: float = setting(0.5, phase=MEASURE)
    # speed only: results are the same for any batch size
    rex_batch_size: int = setting(128, recorded=MEASURE)
    rex_workers: int = setting(1)  # processes measure splits its images across; speed only
    # value hidden pixels are set to, on the normalised tensor (0 = the mean colour)
    rex_mask_value: float = setting(0, phase=MEASURE)
    results_name: str | None = setting(None)  # None: built from the measure settings, e.g. n100-t0.5-r0

    @property
    def measure_junk(self):
        """The junk mixed into measure's images: --junk-measure, or the run's own junk."""
        return self.junk_measure or self.junk


def tagged(tag, kind):
    """Names of the settings whose tag ("phase" or "recorded") includes kind.

    kind is "pretrain", "train" or "measure". For a phase, the fields of its
    PhaseConfig block tagged OWN come too, under their flag names, e.g. "lr.train".
    """
    names = [f.name for f in fields(Config) if kind in f.metadata[tag]]
    if kind in PHASES:
        names += [f"{f.name}.{kind}" for f in fields(PhaseConfig) if "own" in f.metadata[tag]]
    return tuple(names)


# Every field must say what it decides, so a new setting can't silently be left
# out of the run check (which would reuse a run made with a different value).
# Inside PhaseConfig the block decides which run a field belongs to, so OWN is
# the only tag allowed there, and it means nothing anywhere else.
for _cls in (Config, PhaseConfig):
    for _field in fields(_cls):
        _name = f"{_cls.__name__}.{_field.name}"
        if "phase" not in _field.metadata:
            raise TypeError(
                f"{_name} is a plain field: declare it with setting(...) and say "
                "whether it changes results (phase=), is only saved (recorded=), or neither"
            )
        _runs = set(_field.metadata["phase"]) | set(_field.metadata["recorded"])
        if _cls is PhaseConfig and _runs - set(OWN):
            raise TypeError(f"{_name} is tagged {sorted(_runs)}: inside PhaseConfig use OWN, "
                            "the block it sits in decides the phase")
        if _cls is Config and "own" in _runs:
            raise TypeError(f"{_name} is tagged OWN, which only means something inside PhaseConfig")
