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

To check the settings without running anything, add `--dry-run`. It prints the resolved config, the pretrained checkpoint path and the results folder:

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
| `--epochs` | `60` | Fine-tuning epochs; also sets which checkpoints `measure` loads |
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

## Outputs

- Checkpoints: `models/<model>/pretrained.pth` and `models/<model>/epoch_<N>.pth`
- Results: `results/<model>/<JOB_ID>/per_class.csv`, where `JOB_ID` is an environment variable that defaults to `local`

## Things to watch for

- **Flags are not saved between commands.** Pass `measure` the same `--model` and `--epochs` you trained with.
- **Checkpoints can be overwritten.** The checkpoint folder depends only on the model name, so another run with the same model overwrites them, even if other flags differ.
- **Results are appended.** Running `measure` again with the same model and `JOB_ID` adds rows to the existing CSV.
- **`measure` needs every checkpoint.** It loads 0 (the pretrained model) to `epochs - 1`, so it fails if `--save-every` above 1 left gaps. The final epoch's checkpoint is not measured.

## TODO:

This repository has been developed for CIFAR/IMAGENET. This version is configured to exit early if those arent present. Your task is to refactor this repository so that it can run locally with MNIST, and perhaps to generate some OOD data for MNIST with which to trian.