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
| `train` | Fine-tune the pretrained model on the base + OOD mix (run `pretrain` first) |
| `measure` | Measure ReX explanation sizes for the saved checkpoints |
| `all` | Run `pretrain`, `train` and `measure` in order |

Flags go after the task name:

`python3 main.py train --lr 1e-3 --epochs 10`

To check the settings without running anything, add `--dry-run`. It prints the resolved config and the pretrain and fine-tune run folders:

`python3 main.py train --lr 1e-3 --dry-run`

## Flags

A flag overrides one setting for one run. Anything you don't pass keeps its default from `src/config.py`. All tasks accept the same flags, even ones they don't use. `python3 main.py train --help` lists them.

### Data

| Flag | Default | Meaning |
| --- | --- | --- |
| `--data-root` | `./data` | Folder holding the `cifar` subfolder |
| `--imagenet-root` | `./data/imagenet` | ImageNet folder (not affected by `--data-root`) |
| `--num-workers` | `8` | DataLoader worker processes |
| `--batch-size` | `64` | Batch size |
| `--junk-fraction` | `0.2` | Share of the mixed set that is OOD, from 0 to 1 |

### Training

| Flag | Default | Meaning |
| --- | --- | --- |
| `--model` | `vit_base_patch16_224` | timm model name |
| `--pretrain-epochs` | `12` | Pretraining epochs |
| `--epochs` | `60` | Fine-tuning epochs |
| `--save-every` | `1` | Save a checkpoint every N fine-tuning epochs |
| `--lr` | `3e-4` | Learning rate, for both pretrain and train |
| `--wd` | `0.05` | Weight decay, for both pretrain and train |
| `--train-label-smoothing` | `0.1` | Label smoothing for the training loss, for both pretrain and train |
| `--val-label-smoothing` | `0.01` | Label smoothing for the validation loss |

`--lr`, `--wd` and `--train-label-smoothing` each have `.pretrain` and `.train` versions that override them for one phase, for example `--lr.train 1e-3`. A fine-tune setting doesn't change which pretrain run is used.

### Precision

These set the number format for training and validation. They don't affect `measure`.

| Flag | Default | Meaning |
| --- | --- | --- |
| `--precision` | `auto` | `auto`, `fp32`, `bf16` or `fp16`, for both `pretrain` and `train` |
| `--precision.pretrain` | same as `--precision` | Overrides `--precision` for pretraining |
| `--precision.train` | same as `--precision` | Overrides `--precision` for fine-tuning |
| `--gradient-scaling` / `--no-gradient-scaling` | on only for `fp16` | Forces gradient scaling on or off in both phases |

`auto` means `fp16` on a CUDA GPU and `fp32` otherwise. Turning scaling off with `fp16` risks small gradients becoming zero.

`--dry-run` shows what each phase will use on the current machine.

`python3 main.py all --precision.pretrain fp32 --precision.train bf16`

### System

| Flag | Default | Meaning |
| --- | --- | --- |
| `--device` | `auto` | `auto`, `cuda`, `mps` (Apple) or `cpu`. `auto` picks the first available of `cuda`, `mps`, `cpu` |

Asking for a device that isn't available stops with an error.

### Seeds

| Flag | Default | Controls |
| --- | --- | --- |
| `--seed` | not set | Sets all four seeds below |
| `--data-seed` | `0` | Which images are mixed and measured |
| `--pretrain-seed` | `42` | Pretraining's initialisation, shuffling, augmentation and dropout |
| `--train-seed` | `42` | The same for fine-tuning |
| `--rex-seed` | `0` | ReX's explanation search |

A specific flag wins over `--seed`. For example, to repeat fine-tuning with a new seed from the same pretrained model, the same images and the same ReX seed:

`python3 main.py all --train-seed 1`

Seeds must be from 0 to 2**32 - 1. `--dry-run` shows the seeds in use. Each task seeds itself, so running tasks one at a time uses the same seeds as `all`.

The same seed doesn't guarantee identical results on a GPU, or across different hardware or library versions. Changing `--num-workers` also changes the random augmentations.

### Measure

| Flag | Default | Meaning |
| --- | --- | --- |
| `--n-samples` | `100` | Number of images to measure |
| `--rex-threshold` | `0.5` | ReX minimum confidence threshold |
| `--rex-batch-size` | `128` | ReX batch size |

### Runs

| Flag | Default | Meaning |
| --- | --- | --- |
| `--runs-dir` | `runs` | Root folder for all runs |
| `--init-from` | `<runs-dir>/<model>/pretrain-e<pretrain epochs>-s<pretrain seed>` | The pretrain run folder that `pretrain` writes and `train` starts from |
| `--run-name` | built from the junk fraction and seeds, e.g. `junk0.2-d0-t42` | The fine-tune run, inside the pretrain run, that `train` writes and `measure` reads |
| `--overwrite` | off | Replace a run that has different settings, or rerun a finished one |

In default fine-tune names, `s` is used when the data and train seeds are equal (`--seed 7` gives `junk0.2-s7`), otherwise `d` is the data seed and `t` the train seed.

## Outputs

Each pretrain run has its own folder, and each fine-tune run sits inside the pretrain run it started from:

```text
runs/<model>/
  pretrain-e12-s42/                 pretrain run
    config.json
    history.jsonl
    checkpoints/epoch_012.pth
    junk0.2-d0-t42/                 fine-tune run started from it
      config.json
      history.jsonl
      checkpoints/epoch_000.pth     copy of the pretrain checkpoint it started from
                  epoch_001.pth ...
      results/per_class.csv
    junk0.5-d0-t42/                 another fine-tune of the same pretrain
  pretrain-e30-s42/
    junk0.2-d0-t42/                 same fine-tune settings, different pretrain
```

- `config.json` is written when the run starts. `settings` holds what changes the trained model: model, image size, normalisation, batch size, epochs, lr, weight decay, label smoothing, precision (resolved, so `auto` is stored as `fp16` or `fp32`), seeds, and for a fine-tune the junk fraction and junk label. `recorded` holds things that don't: data folders, `num_workers`, device, validation label smoothing and `save_every`. A fine-tune also stores `init_from` and a copy of its pretrain run's `config.json`.
- `history.jsonl` gets one line per command run on that folder: the task, what happened (started, skipped, restarted or overwritten), time, git commit, whether there were uncommitted changes, the command line, `JOB_ID`, host, device and torch version.
- The last epoch is always saved. `--save-every` adds checkpoints in between. A pretrain run saves only its last epoch.
- `measure` measures every checkpoint in `checkpoints/`, including 0.

### Reusing and protecting runs

Before `pretrain` or `train` starts, it compares its `settings` with the run folder's `config.json`:

| Folder | What happens |
| --- | --- |
| Doesn't exist | The run starts |
| Same settings, finished (last checkpoint saved) | Skipped: the finished run is reused. `all` only retrains what's missing |
| Same settings, not finished | Its checkpoints and results are deleted and it starts again |
| Different settings | Stops and lists the differences. Use `--run-name` or `--init-from` for a new run, or `--overwrite` |
| Any, with `--overwrite` | Its checkpoints, results and `config.json` are deleted and it starts again |

`--overwrite` refuses to replace a pretrain run that has fine-tune runs inside it, since their checkpoint 0 came from it. Delete those first.

`measure` stops if the run was trained with different settings from the ones given, except precision, so a GPU run can be measured on the CPU.

`num_workers` isn't compared, but in this code it does change which random augmentations each image gets.
- `src/analysis/visualize.py` looks for `per_class.csv` files under `runs/` (`--results-dir`).
- `src/analysis/sample.py` takes the checkpoint to explain with `--checkpoint`.

## Things to watch for

- **Flags are not read back from `config.json`.** `measure` needs the same flags you trained with, both to find the run and to pass the settings check.
- **Results are appended.** Running `measure` again on a run adds rows to its `per_class.csv`.

## TODO:

This repository has been developed for CIFAR/IMAGENET. This version is configured to exit early if those arent present. Your task is to refactor this repository so that it can run locally with MNIST, and perhaps to generate some OOD data for MNIST with which to trian.