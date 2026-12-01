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
| `--lr` | `3e-4` | Learning rate |
| `--wd` | `0.05` | Weight decay |
| `--train-label-smoothing` | `0.1` | Label smoothing for the training loss |
| `--val-label-smoothing` | `0.01` | Label smoothing for the validation loss |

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
| `--seed` | not set | Sets all three seeds below |
| `--data-seed` | `0` | Which images are mixed and measured |
| `--train-seed` | `42` | Model initialisation, shuffling, augmentation and dropout |
| `--rex-seed` | `0` | ReX's explanation search |

A specific flag wins over `--seed`. For example, to repeat training with new seeds while keeping the same images and ReX seed:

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
| `--run-name` | built from the junk fraction and seeds, e.g. `junk0.2-d0-t42` | The fine-tune run that `train` writes and `measure` reads |
| `--init-from` | `<runs-dir>/<model>/pretrain-e<pretrain epochs>-s<train seed>` | The pretrain run folder that `pretrain` writes and `train` starts from |

In default names, `s` is used when the seeds are equal (`--seed 7` gives `junk0.2-s7`), otherwise `d` is the data seed and `t` the train seed.

## Outputs

Each run gets its own folder:

```text
runs/<model>/
  pretrain-e12-s42/                 pretrain run
    config.json
    history.jsonl
    checkpoints/epoch_012.pth
  junk0.2-d0-t42/                   fine-tune run
    config.json
    history.jsonl
    checkpoints/epoch_000.pth       copy of the pretrain checkpoint it started from
                epoch_001.pth ...
    results/per_class.csv
```

- `config.json` is written once, when the run starts. It holds every setting that affects results, with the seeds filled in. A pretrain run leaves out the junk, fine-tune and measure settings. A fine-tune run also records `init_from` and a copy of that pretrain run's `config.json`.
- `history.jsonl` gets one line per command run on that folder: the task, time, git commit, whether there were uncommitted changes, the command line, `JOB_ID`, host, device and torch version.
- `measure` measures every checkpoint in `checkpoints/`, including 0.
- `src/analysis/visualize.py` looks for `per_class.csv` files under `runs/` (`--results-dir`).
- `src/analysis/sample.py` takes the checkpoint to explain with `--checkpoint`.

## Things to watch for

- **Flags are not read back from `config.json`.** To find the run, `measure` needs the same `--model`, `--junk-fraction` and seeds you trained with, or the same `--run-name`.
- **Runs with the same name share a folder.** Changing a setting that isn't in the name, such as `--lr`, writes into the existing run and overwrites its checkpoints. Give it a different `--run-name`.
- **Results are appended.** Running `measure` again on a run adds rows to its `per_class.csv`.
- **The last epoch is only saved if it is a multiple of `--save-every`.**

## TODO:

This repository has been developed for CIFAR/IMAGENET. This version is configured to exit early if those arent present. Your task is to refactor this repository so that it can run locally with MNIST, and perhaps to generate some OOD data for MNIST with which to trian.