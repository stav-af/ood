# Train-test loop for models with Out of Distribution (OOD) Classes

## Getting started

`pip3 install -r requirements.txt`

### Data

Both datasets must be on disk before you run `train` or `measure`. `pretrain` requires the base non OOD dataset.

For CIFAR-100 *Base* and ImageNet-1K *OOD*: 

- **CIFAR-100** goes in `./data/cifar`. The code will not download it if it is missing, so fetch it once:

  `python3 -c "from torchvision import datasets; datasets.CIFAR100('./data/cifar', download=True)"` 

- **ImageNet** (the OOD data) goes in `./data/imagenet`, with both the `train` and `val` splits, laid out as `torchvision.datasets.ImageNet` expects. It has to be downloaded manually.

Parquet support is **WIP**

## Usage

`python3 main.py <task> [flags]`

| Task | What it does |
| --- | --- |
| `pretrain` | Train on the base dataset only |
| `train` | Train the pretrained model on the base + OOD mix (run `pretrain` first) |
| `measure` | Measure ReX explanation sizes for the saved checkpoints |
| `all` | Run `pretrain`, `train` and `measure` in order |

Flags go after the task name:

`python3 main.py train --lr 1e-3 --epochs.train 10`

To check the settings without running anything, add `--dry-run`. It prints the resolved config and the pretrain and train run folders:

`python3 main.py train --lr 1e-3 --dry-run`

### Presets

A preset is a file of flags, given as `@path`. Each line holds flags as you'd type them; blank lines and `# comments` are skipped:

```
# presets/vit-cifar.txt
--dataset cifar100
--precision bf16
--epochs.train 60
```

`python3 main.py all @presets/vit-cifar.txt --seed.train 3 --data-seed 3`

A preset is read in where it stands on the command line, and a flag given twice keeps its last value, so **put presets first**: flags after a preset win over it, flags before it lose. Presets stack (`@presets/a.txt @presets/b.txt`, the later one winning). Every value goes through the same checks as a typed flag, so a bad value or an unknown flag in a preset stops the program at once.

Settings are applied in this order, each layer winning over the ones before:

1. the `Config` defaults (`src/config.py`)
2. the dataset's preset (`preset=` in `DATASETS`, `src/data.py`), chosen by `--dataset`
3. plain flags that set both phases (`--lr`), from presets or typed
4. every other flag (`--lr.train`, `--model`, ...), from presets or typed
5. what the dataset decides, filled in where still unset: classes, junk label, image size, normalisation, and `--junk-measure` (the run's own `--junk`)

`history.jsonl` records each preset's path and a hash of its contents at launch; the resolved settings themselves are in `config.json`.

## Flags

A flag overrides one setting for one run. Anything you don't pass keeps its default from `src/config.py`. All tasks accept the same flags, even ones they don't use. `python3 main.py train --help` lists them.

### Data

| Flag | Default | Meaning |
| --- | --- | --- |
| `--dataset` | `cifar100` | Base dataset, from the `DATASETS` registry in `src/data.py`: `cifar100` or `mnist` |
| `--junk` | the dataset's preset (`imagenet` for CIFAR-100) | Where the junk images come from, from the `JUNK` registry: `imagenet` (CIFAR-100 only), `fashion` (MNIST only) or `none` (the control arm: train on the base dataset only; see [The control arm](#the-control-arm-no-junk)) |
| `--junk-measure` | the run's own `--junk` | The junk mixed into the images `measure` explains, from the same registry. Changes only `measure`, and adds e.g. `-fashion0.2` to the results folder name |
| `--norm-mean`, `--norm-std` | the dataset's | Normalisation, one value per channel, e.g. `--norm-mean 0.1307 --norm-std 0.3081` for one-channel data |
| `--data-root` | `./data` | Folder holding the `cifar` subfolder |
| `--imagenet-root` | `./data/imagenet` | ImageNet folder (not affected by `--data-root`) |
| `--num-workers` | `8` | DataLoader worker processes |
| `--batch-size` | `64` | Batch size |
| `--junk-fraction` | `0.2` | Share of the mixed set that is OOD, from 0 to 1. With `--junk none`, it only sets the share in measure's `--junk-measure` mix |

### Training

| Flag | Default | Meaning |
| --- | --- | --- |
| `--model` | the dataset's preset (`vit_base_patch16_224` for CIFAR-100) | A name from the `MODELS` registry in `src/models.py` (`mnist_mlp`), or any timm model name |
| `--val-label-smoothing` | `0.01` | Label smoothing for the validation loss, in both phases |

Every other training setting belongs to one phase, and its flag says which: `--X.pretrain` or `--X.train`.

| Flag | Default (pretrain / train) | Meaning |
| --- | --- | --- |
| `--epochs.X` | `12` / `12` | Epochs |
| `--seed.X` | `42` / `42` | Initialisation, shuffling, augmentation and dropout (see [Seeds](#seeds)) |
| `--lr.X` | `3e-4` | Learning rate |
| `--wd.X` | `0.05` | Weight decay |
| `--label-smoothing.X` | `0.1` | Label smoothing for the training loss |
| `--save-every.X` | not set / `1` | Save a checkpoint every N epochs. The last epoch is always saved, so not set means the last only |

`--lr`, `--wd` and `--label-smoothing` also have a plain version that sets both phases. The phase version wins over it: `--lr 1e-3 --lr.pretrain 5e-4` gives pretrain `5e-4` and train `1e-3`. A train setting doesn't change which pretrain run is used.

### Precision

These set the number format for training and validation. They don't affect `measure`.

| Flag | Default | Meaning |
| --- | --- | --- |
| `--precision` | `auto` | `auto`, `fp32`, `bf16` or `fp16`, for both `pretrain` and `train` |
| `--precision.pretrain` / `.train` | same as `--precision` | For one phase |
| `--gradient-scaling` / `--no-gradient-scaling` | on only for `fp16` | Forces gradient scaling on or off in both phases |
| `--gradient-scaling.pretrain` / `.train` (and `--no-...`) | same as above | For one phase |

`auto` means `fp16` on a CUDA GPU and `fp32` otherwise. Turning scaling off with `fp16` risks small gradients becoming zero.

`--dry-run` shows what each phase will use on the current machine.

`python3 main.py all --precision.pretrain fp32 --precision.train bf16`

### System

| Flag | Default | Meaning |
| --- | --- | --- |
| `--device` | `auto` | `auto`, `cuda`, `mps` (Apple) or `cpu`. `auto` picks the first available of `cuda`, `mps`, `cpu` |

Asking for a device that isn't available stops with an error.

### Profiling

| Flag | Default | Meaning |
| --- | --- | --- |
| `--profile` | `none` | `timers`: per-epoch and per-checkpoint timings. `torch`: `torch.profiler` over a few steps |
| `--profile-steps` | `20` | `torch`: training steps to record (measure records at most 3 images) |

Profiling doesn't change results. See [Profiling](#profiling-1) below.

### Seeds

| Flag | Default | Controls |
| --- | --- | --- |
| `--data-seed` | `0` | Which junk images the train run mixes in, and which images `measure` explains |
| `--seed.pretrain` | `42` | Pretraining's initialisation, shuffling, augmentation and dropout |
| `--seed.train` | `42` | The same for the train run |
| `--rex-seed` | `0` | ReX's explanation search |

Each seed is set on its own; there is no flag that sets them all. For example, to repeat the train run with a new seed from the same pretrained model, the same images and the same ReX seed:

`python3 main.py all --seed.train 1`

Seeds must be from 0 to 2**32 - 1. `--dry-run` shows the seeds in use. Each task seeds itself, so running tasks one at a time uses the same seeds as `all`.

The same seed doesn't guarantee identical results on a GPU, or across different hardware or library versions. Changing `--num-workers` also changes the random augmentations.

### Measure

| Flag | Default | Meaning |
| --- | --- | --- |
| `--n-samples` | `100` | Number of images to measure |
| `--rex-threshold` | `0.5` | ReX minimum confidence threshold |
| `--rex-mask-value` | `0` | Value hidden pixels get, in the normalised numbers the model sees. With normalisation, `0` is the mean colour; `-mean/std` is black |
| `--rex-workers` | `1` | Processes to split the measured images across. Speed only: 1 and 8 workers give byte-identical results. Each worker loads its own copy of the model |
| `--rex-batch-size` | `128` | ReX batch size. Speed only: results are the same for any batch size |
| `--results-name` | built from the measure settings, e.g. `n100-t0.5-r0`; `-m<value>` is added for a `--rex-mask-value` other than 0, and `-fashion0.2` with `--junk-measure` | Results folder inside the run |

`--rex-seed` is under Seeds. ReX hides pixels by setting them to `--rex-mask-value` in the numbers the model sees. With normalised data, `0` is the dataset's mean colour. With unnormalised data, `0` is black.

### Runs

| Flag | Default | Meaning |
| --- | --- | --- |
| `--runs-dir` | `runs` | Root folder for all runs |
| `--init-from` | `<runs-dir>/<dataset>/<model>/pretrain-e<pretrain epochs>-s<pretrain seed>` | The pretrain run folder that `pretrain` writes and `train` starts from |
| `--run-name` | built from the junk source, fraction and seeds, e.g. `imagenet0.2-d0-t42` | The train run, inside the pretrain run, that `train` writes and `measure` reads |
| `--overwrite` | off | Replace a run that has different settings, or rerun a finished one. With `measure`, replace the results folder and measure every checkpoint again |
| `--break-lock` | off | Train in a run folder even if its `lock.json` says another process holds it and that can't be checked (see [Interrupted runs and locks](#interrupted-runs-and-locks)) |

Default train run names start with the junk source and fraction (`imagenet0.2`), or `none` for the control arm. `s` is used when the data and train seeds are equal (`--data-seed 7 --seed.train 7` gives `imagenet0.2-s7`), otherwise `d` is the data seed and `t` the train seed.

### Datasets and junk

Datasets and junk sources are chosen by name from two registries in `src/data.py`:

| Registry | Entries | A builder returns |
| --- | --- | --- |
| `DATASETS` | `cifar100`, `mnist` | The clean train and test sets, plus a spec: number of classes, channels, image size, normalisation and augmentation |
| `JUNK` | `imagenet`, `fashion`, `none` | Given the base train and test sets: the base sets to use, and junk train and test sets with every image labelled as junk |

The dataset decides `num_classes` (its classes plus one junk class), the junk label (the last class, `100` for CIFAR-100), the image size and the normalisation. Those are filled in when the config is built, and `--dry-run` shows them.

A junk builder receives the base sets, so junk can be a second dataset (`imagenet` returns the base sets unchanged) or a rule that moves some base images into the junk class.

A dataset can also have a **preset**: defaults used whenever that dataset is chosen. Flags you pass still win.

| Dataset | Spec | Preset |
| --- | --- | --- |
| `cifar100` | 100 classes (junk = 100), 3 × 224 × 224, ImageNet normalisation, random crop (padding 8) and flips | none (the `Config` defaults) |
| `mnist` | 10 classes (junk = 10), 1 × 28 × 28, **unnormalised**, random crop (padding 2), no flips | `--junk fashion --model mnist_mlp --epochs.pretrain 3 --epochs.train 10` |

MNIST is unnormalised so that ReX's mask value `0` is black: hiding a pixel erases ink. `--norm-mean 0.1307 --norm-std 0.3081` normalises it instead (as on the `mnist_michaela` branch), and `--rex-mask-value -0.4242` then keeps hidden pixels black.

MNIST and FashionMNIST are read from `<data-root>/mnist` and `<data-root>/fashion_mnist`, and downloaded there if missing.

Models are chosen by name from the `MODELS` registry in `src/models.py` (`mnist_mlp`: Michaela's MLP, flatten → 128 → ReLU → classes). Any other name is built with timm, untrained.

To add a dataset or junk source, write its builder and add one entry to the registry. Nothing else in the pipeline names a dataset.

If a dataset's folder is missing, the run stops with an error naming the folder.

## Outputs

Runs are grouped by dataset and model. Each pretrain run has its own folder, and each train run sits inside the pretrain run it started from:

```text
runs/<dataset>/<model>/
  pretrain-e12-s42/                 pretrain run
    config.json
    history.jsonl
    metrics.jsonl
    checkpoints/epoch_012.pth
    imagenet0.2-d0-t42/                 train run started from it
      config.json
      history.jsonl
      metrics.jsonl
      lock.json                     only while a process is training in it
      resume.pt                     only until it finishes: the state to carry on from
      checkpoints/epoch_000.pth     copy of the pretrain checkpoint it started from
                  epoch_001.pth ...
      results/
        n100-t0.5-r0/               one folder per set of measure settings
          measure.json
          per_class_epoch_000.csv ...   one per measured checkpoint, one row per class
          per_image_epoch_000.csv ...   one per measured checkpoint, one row per image
        n100-t0.3-r0/               the same checkpoints, another threshold
    imagenet0.5-d0-t42/                 another train run from the same pretrain
    none-d0-t42/                        the control arm (--junk none)
      results/n100-t0.5-r0-imagenet0.2/   measured on the imagenet0.2 mix (--junk-measure)
  pretrain-e30-s42/
    imagenet0.2-d0-t42/                 same train settings, different pretrain
```

- `config.json` is written when the run starts. `settings` holds what changes the trained model, under the same names as the flags (`"lr.train"`): model, image size, normalisation, batch size, and the run's own phase settings (epochs, seed, lr, weight decay, label smoothing, precision resolved so `auto` is stored as `fp16` or `fp32`); a train run adds the junk source and fraction, junk label and data seed. `recorded` holds things that don't: data folders, `num_workers`, device, validation label smoothing and `save_every.X`. It also holds `version` (the format, now 2; folders in an older format are refused, so delete or retrain them), `kind` (`pretrain` or `train`) and `settings_hash`, a hash of `settings`. A train run adds `parent`: the pretrain folder's path, its `settings_hash` and a copy of its `config.json`.
- `history.jsonl` gets one line per command run on that folder: the task, what happened (started, skipped, resumed from epoch k, restarted or overwritten; a resume after the git commit changed says so), the results folder for `measure`, time, git commit, whether there were uncommitted changes, the command line and the presets it read (with a hash of each), `JOB_ID` (Kubernetes) and under SLURM the job's variables (`SLURM_JOB_ID`, array job and task IDs, `SLURM_RESTART_COUNT` for requeues, partition, CPUs, nodes), host, device and torch version.
- `metrics.jsonl` gets one line per training epoch: phase, epoch, learning rate, `train_loss` and `train_acc_running` (averaged over the epoch's batches as they were trained on: augmented, in train mode, while the weights changed, so not a clean train-set accuracy), `val_loss` and `val_acc`.
- The last epoch is always saved. `--save-every.X` adds checkpoints in between. By default a pretrain run saves only its last epoch, and a train run every epoch.
- `measure` measures every checkpoint in `checkpoints/`, including 0, and writes two files per checkpoint into the results folder (see [Results files](#results-files)). Each file is written whole when its checkpoint finishes, so an interrupted `measure` leaves no partial file.
- Each set of measure settings gets its own results folder, so one run can be measured several ways. `measure.json` holds `settings` (measure junk and fraction, data seed, number of samples, ReX threshold, ReX seed, mask value), which are compared, and `recorded` (ReX batch size, ReX version, device), which aren't.
- If the results folder exists with different `settings`, `measure` stops and lists them. Use `--results-name` for a new folder, or `--overwrite` to replace it.
- Checkpoints that already have both results files are skipped, so running `measure` again continues where it stopped. If every checkpoint is done, no data is loaded. `--overwrite` deletes the results folder and measures every checkpoint again.
- `python3 -m src.analysis.visualize` reads every results folder under `runs/` (`--results-dir`) and writes plots to `visualizations/` (`--out-dir`):
  - `collated_per_class.csv` and `collated_per_image.csv`: every row from every results folder, with the model, pretrain, run and results folder names, plus its `measure.json` settings, as columns.
  - `<dataset>/<model>/<pretrain>/<run>/<results>/`: one set of plots per results folder, so runs with different settings aren't pooled. It includes `overall_by_checkpoint.csv` (mean and stdev of explanation size, and accuracy, per checkpoint) and plots of explanation size and accuracy per class. Class 100 is labelled `junk`, and the final checkpoint is green.
  - `junk_vs_real_by_checkpoint.png` and `.csv`, in the same folder: for junk and for real images separately, the mean explanation size and the model's mean probability of junk at each checkpoint, with ±1 standard deviation bands. The CSV also has the number of images, the share predicted as junk, and accuracy.
- `src/analysis/sample.py` takes the checkpoint to explain with `--checkpoint`.

### Results files

Explanation size is the fraction of pixels in ReX's sufficient explanation, from 0 to 1.

`per_image_epoch_NNN.csv` has one row per measured image:

| Column | Meaning |
| --- | --- |
| `idx` | Checkpoint epoch |
| `image` | The image's index in the mixed test set |
| `true_class` | The image's label. `100` (`ood_label`) is junk |
| `pred_class` | The model's prediction |
| `is_junk` | Whether the image is junk (`true_class` is the junk label) |
| `correct` | Whether `pred_class` equals `true_class` |
| `size` | Explanation size |
| `p_junk` | The model's softmax probability for the junk label |
| `entropy` | Entropy of the model's softmax output, in nats: 0 when it's certain, up to ln(101) ≈ 4.62 when every class is equally likely |

`per_class_epoch_NNN.csv` summarises the same images by true class:

| Column | Meaning |
| --- | --- |
| `idx` | Checkpoint epoch |
| `class` | True class |
| `mean`, `stdev` | Mean and standard deviation of the explanation sizes (`stdev` is 0 for a class with one image) |
| `accuracy`, `correct`, `total` | Share, number correct, and number of images of that class |

With `--n-samples 100` and 101 classes, most classes have one image, so the per-image file is the better place to compare junk and real images.

### Reusing and protecting runs

Before `pretrain` or `train` starts, it compares its `settings` with the run folder's `config.json`:

| Folder | What happens |
| --- | --- |
| Doesn't exist | The run starts |
| Same settings, finished (last checkpoint saved) | Skipped: the finished run is reused. `all` only retrains what's missing |
| Same settings, not finished, with `resume.pt` | Resumed after its last finished epoch (see below) |
| Same settings, not finished, no `resume.pt` | Its checkpoints, results and metrics are deleted and it starts again |
| Different settings | Stops and lists the differences. Use `--run-name` or `--init-from` for a new run, or `--overwrite` |
| Any, with `--overwrite` | Its checkpoints, results and `config.json` are deleted and it starts again |

`--overwrite` refuses to replace a pretrain run that has train runs inside it, since their checkpoint 0 came from it. Delete those first.

A train run, and `measure`, also check that the pretrain folder is still the one the train run started from: its `settings_hash` must match the one saved in the train run's `parent`. If it differs (the pretrain was retrained with other settings) it stops; if the pretrain's `config.json` is gone it warns and goes on.

`measure` stops if the run was trained with different settings from the ones given, except precision, so a GPU run can be measured on the CPU. It also stops if the run hasn't finished training: its later checkpoints may still be redone.

### Interrupted runs and locks

A run that is killed (time limit, preemption, a crash, Ctrl-C) carries on when the same command is run again:

- At the end of every epoch but the last, after its metrics line and checkpoint, training writes `resume.pt`: the model, optimizer, learning rate schedule, gradient scaler, epoch, the Python, NumPy, torch and CUDA random states, and each loader's generator, which decides the next epoch's shuffle order and its workers' augmentations. It is overwritten each epoch (for ViT-B about 1 GB: weights plus AdamW's two running averages) and deleted when the run finishes.
- On the next launch, a run with the same settings that didn't finish resumes after the epoch in `resume.pt`. Anything a half-done epoch left (a checkpoint or `metrics.jsonl` line after it) is deleted first.
- On the CPU, a resumed run matches an uninterrupted one exactly: the same weights at every checkpoint and the same `metrics.jsonl`, with `num_workers` 0 or more. On a GPU, `cudnn.benchmark` makes even two uninterrupted runs differ slightly.
- Data workers are started afresh each epoch (no `persistent_workers`), so that the loader's generator is all that decides their augmentations.
- If the code changed (another git commit) since the epochs already trained, it warns, resumes, and records both commits in `history.jsonl`.

While `pretrain` or `train` runs, the run folder holds `lock.json` (host, process ID, `SLURM_JOB_ID`), so two jobs never train in one folder. A lock left by a process that died is taken over once its holder is known to be gone:

| Lock held by | What happens |
| --- | --- |
| This SLURM job (a requeue keeps `SLURM_JOB_ID`) | Taken |
| Another SLURM job | Asks `squeue`: refused while the job is pending, running or completing, taken once it has ended |
| A process on this machine, no SLURM | Refused while the process runs, taken once it has ended |
| Another machine, and `squeue` can't tell | Refused. Pass `--break-lock` if you're sure nothing is training in it |

On CREATE, a job that runs out of time or is preempted can simply be submitted again, or requeued:

```bash
#SBATCH --requeue              # preempted jobs go back in the queue, keeping their job ID
#SBATCH --open-mode=append     # the requeued job's output is added to the same log
python3 main.py all @presets/vit-cifar.txt
```

Finished runs are skipped and the unfinished one resumes; `measure` skips checkpoints already measured.

`num_workers` isn't compared, but in this code it does change which random augmentations each image gets.

### Adding a setting

Every field of `Config` (`src/config.py`) is declared with `setting(default, ...)`, which says what the setting decides. The run check builds its lists from these tags:

| Tag | Meaning | Example |
| --- | --- | --- |
| `phase=FULL_TRAIN`, `PRETRAIN`, `TRAIN` or `MEASURE` | Changes those runs' results: compared, and a run with a different value isn't reused | `batch_size: int = setting(64, phase=FULL_TRAIN)` |
| `recorded=...` | Saved in `config.json` or `measure.json`, not compared | `num_workers: int = setting(8, recorded=FULL_TRAIN)` |
| `phase=OWN` / `recorded=OWN` | Only inside `PhaseConfig`: the same, for the run of the block's own phase | `lr: float = setting(3e-4, phase=OWN)` |
| `derived="..."` | Turned into a compared value by code, which the text names | none left; precision is tagged `OWN` but compared resolved |
| none | Speed or naming only | `rex_workers: int = setting(1)` |

A field declared without `setting(...)` stops the program at start-up, so a new setting can't be left out of the check by accident. A tag holds a tuple: `PRETRAIN = ("pretrain",)` needs its trailing comma, since `("pretrain")` is a string and `"train" in "pretrain"` is true. A per-phase setting goes in `PhaseConfig`, tagged `OWN`, and gets its `--X.pretrain`/`--X.train` flags from one entry in `PHASE_FLAGS` in `src/cli.py` (add it to `SHARED` too for a plain `--X`). Any other setting goes in `Config` and gets its flag in `_config_flags`, with `dest` set to the setting's name (argparse derives it from the flag: `--batch-size` gives `batch_size`, `--epochs.train` gives `epochs.train`). A flag whose `dest` isn't a setting name also stops the program at start-up, since nothing would ever read it. Give it a value check from the same file (`positive_int`, `fraction`, `positive_float`, …) so a bad value fails at once with a clear message.

## Running experiments

Pretraining is the expensive part, so train each pretrain once and start as many train runs from it as you need. Add `--dry-run` to any command to see which folders it will use before running it.

### One full run

```bash
python3 main.py all
```

On MNIST, with FashionMNIST junk and the MLP (runs on a laptop CPU):

```bash
python3 main.py all --dataset mnist
```

This creates `runs/cifar100/vit_base_patch16_224/pretrain-e12-s42/`, then `runs/cifar100/vit_base_patch16_224/pretrain-e12-s42/imagenet0.2-d0-t42/` inside it, and measures every saved checkpoint. Running the same command again retrains nothing: both runs are finished, so only `measure` runs again.

### Several train runs from one pretrain

Change only train settings and the same pretrain run is reused. Each train run gets its own folder inside it:

```bash
python3 main.py all --junk-fraction 0.5   # → pretrain-e12-s42/imagenet0.5-d0-t42/
python3 main.py all --seed.train 1        # → pretrain-e12-s42/imagenet0.2-d0-t1/
python3 main.py all --seed.train 2        # → pretrain-e12-s42/imagenet0.2-d0-t2/
```

Train settings are `--junk`, `--junk-fraction`, `--data-seed` and every `--X.train` flag. A plain `--lr`, `--wd`, `--label-smoothing`, `--precision` or `--gradient-scaling` changes both phases, so it needs a new pretrain.

### The control arm (no junk)

`--junk none` trains on the base dataset alone, from the same pretrain run as the junk runs. It answers what training does without junk:

```bash
python3 main.py all --dataset mnist                                # → pretrain-e3-s42/fashion0.2-d0-t42/
python3 main.py all --dataset mnist --junk none --junk-measure fashion
                                     # → pretrain-e3-s42/none-d0-t42/results/n100-t0.5-r0-fashion0.2/
```

- Both arms see every base image: the junk mix already uses all of them and adds junk on top (MNIST: 60,000 digits + 15,000 FashionMNIST). So the junk images are the only difference. Both run the same number of epochs; the control has fewer steps per epoch (60,000 images instead of 75,000), and the cosine learning rate steps per epoch, so it is the same in both.
- The model keeps its junk output (11 or 101 classes), so it loads the same pretrain checkpoint. No image is labelled junk, so `p_junk` shows how much probability lands on an output that was never trained on anything.
- `--junk-measure fashion` measures the control on the same images, in the same order, as the fashion run: the images depend only on the dataset, the measure junk, `--junk-fraction` and the data seed. The two `per_image_epoch_NNN.csv` files then line up row by row, and checkpoint 0 (the shared pretrain weights) gives identical files.
- Without `--junk-measure`, the control is measured on base images only (results folder `n100-t0.5-r0`).
- `--junk-measure` works on any run, e.g. `--junk-measure none` measures a junk run on base images only.

### A different pretrain

Change a pretrain setting and a new pretrain run is made, with its own train runs inside it:

```bash
python3 main.py all --epochs.pretrain 30   # → pretrain-e30-s42/imagenet0.2-d0-t42/
python3 main.py all --seed.pretrain 7      # → pretrain-e12-s7/imagenet0.2-d0-t42/
```

Pretrain settings that aren't in the folder name, such as `--lr.pretrain` or `--precision.pretrain`, need a new folder name, because the existing pretrain run will refuse them:

```bash
python3 main.py all --lr.pretrain 1e-3 --init-from runs/cifar100/vit_base_patch16_224/pretrain-e12-lr1e-3
```

### A train setting that isn't in the name

The default train run name only includes the junk fraction and seeds. To try, say, another train learning rate next to the existing run, name it:

```bash
python3 main.py all --lr.train 1e-3 --run-name imagenet0.2-lr1e-3
```

Without `--run-name`, it stops and lists the difference, so the existing run is never overwritten by mistake.

### Starting from someone else's pretrain

`--init-from` takes any pretrain run folder:

```bash
python3 main.py train --init-from /shared/runs/cifar100/vit_base_patch16_224/pretrain-e12-s42
```

The train run is written inside that folder, so you need write access there.

### Measuring again

`measure` finds the run from the same flags you trained with:

```bash
python3 main.py measure --lr.train 1e-3 --run-name imagenet0.2-lr1e-3
```

If a flag is missing or different, it stops and lists the difference instead of measuring the wrong run.

Or point it at the folder, and the training settings are read from its `config.json`:

```bash
python3 main.py measure --run runs/mnist/mnist_mlp/pretrain-e3-s42/fashion0.2-d0-t42
python3 main.py measure --run runs/mnist/mnist_mlp/pretrain-e3-s42/none-d0-t42 --junk-measure fashion
```

`--run` is for `measure` only. Measure flags (`--junk-measure`, `--n-samples`, `--rex-seed`, `--mask-value`, ...), speed and device flags can be given; flags that would change training (`--lr.train`, `--junk`, `--run-name`, ...) are refused. `--junk-fraction` is allowed only on a control run (`--junk none`), which has no fraction of its own.

### Finding out what a run is

- The folder path gives the model, pretrain run and train run.
- `config.json` has every setting that affects the trained model, plus the pretrain run's settings for a train run.
- `history.jsonl` lists every command run on that folder, with the git commit, so you can see which code produced it.
- To compare runs, read the `config.json` files under `runs/`. Every results file is in a run folder whose `config.json` describes it.

### Starting again

- `--overwrite` replaces a train run, or a pretrain run with no train runs inside it.
- To redo a pretrain that has train runs, delete its folder (`rm -r runs/<dataset>/<model>/pretrain-e12-s42`). This deletes its train runs too.

## Profiling

Training is tensor work on the GPU; `measure` is mostly ReX's search loop, which is plain Python. They need different tools:

| Tool | Answers | How |
| --- | --- | --- |
| Timers | Per epoch: seconds waiting for data, in training steps and in evaluation, and images per second. Per checkpoint in `measure`: seconds in ReX's search and in the model's confidence pass | `--profile timers`. Near-zero cost. Appended to `<run>/logs/timings.jsonl` and printed |
| `torch.profiler` | Which PyTorch operations and GPU kernels cost the most | `--profile torch`. Training: 1 skipped, 2 warm-up and `--profile-steps` recorded steps, written to `<run>/profile/<phase>_ops.txt` (a table) and `<phase>_trace.json` (open at [ui.perfetto.dev](https://ui.perfetto.dev)). `measure`: its first checkpoint's first 3 images, table only (`measure_epoch_NNN_ops.txt`), since ReX's trace is ~40 MB per MNIST image |
| py-spy | Where wall time goes in Python, including inside ReX, which `torch.profiler` can't see | No code change: `pip install py-spy`, then `py-spy record -o measure.svg -- python3 main.py measure ...` for a flame graph, or `py-spy top --pid <pid>` on a running job. It may need `sudo` on Linux |

Training steps are labelled `forward`, `backward` and `optimizer`, and measure's work `rex_search` and `confidence`, so they show by name in the tables and trace.

If data wait is a large share of training time, the GPU is waiting for data: more `--num-workers` helps, model-side tuning doesn't. GPU work is asynchronous, but `loss.item()` in every training step waits for it, so step times include the GPU's work. For the same reason, in a py-spy flame graph GPU time shows up under `.item()`.

## Things to watch for

- **Flags are read back from `config.json` only with `measure --run`.** Without it, `measure` needs the same flags you trained with, both to find the run and to pass the settings check.
- **The ReX version is recorded, not compared.** After upgrading ReX, measuring into an existing results folder mixes versions. Use `--results-name` or `--overwrite` to keep them apart.

## TODO:

This repository has been developed for CIFAR/IMAGENET. This version stops with an error naming the missing folder if those aren't present. Your task is to refactor this repository so that it can run locally with MNIST, and perhaps to generate some OOD data for MNIST with which to trian.