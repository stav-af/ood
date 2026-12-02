import torch
import statistics
from torch.utils.data import DataLoader
import csv
import time
from pathlib import Path

from rex_xai.lib import ReX
from rex_xai.input.input_data import Data

from src.data import image_shape, stratified_subset
from src.config import Config
from src.utils.device import get_device
from src.utils.naming import per_image_path, results_path
from src.utils.profiling import append_jsonl, logs_dir, maybe_torch_profiler
from src.utils.runs import write_atomic
from src.utils.seed import get_seed, seed_everything

from PIL import Image


def tensor_to_pil(x, mean, std):
    # x: [C, H, W] with C = 3 (RGB picture) or 1 (greyscale picture)
    x = x.detach().cpu().clone()
    mean = torch.tensor(mean).view(-1, 1, 1)
    std = torch.tensor(std).view(-1, 1, 1)
    x = x * std + mean
    x = x.clamp(0, 1)
    x = (x * 255).byte().permute(1, 2, 0).numpy()
    if x.shape[2] == 1:
        x = x[:, :, 0]  # greyscale: PIL wants [H, W]
    return Image.fromarray(x)


def write_csv(rows, path):
    """Write all rows to path, replacing any old file.

    Written whole at the end, so an interrupted measure leaves no file
    and the checkpoint is measured again next time.
    """
    def write(tmp):
        with open(tmp, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    write_atomic(path, write)


def measure(cfg: Config, model, data, results_folder, epoch, n_samples=None, torch_profile=False):
    """Measure one checkpoint; write its per-image and per-class CSVs into results_folder.

    --profile timers logs ReX and model time for this checkpoint; with
    torch_profile and --profile torch, torch.profiler records its first images.
    """
    idx = str(epoch)
    if n_samples is None:
        n_samples = cfg.test_size

    # if not torch.cuda.is_available():
    #     raise RuntimeError("CUDA not available")

    if len(data) == 0:
        raise ValueError("Dataset is empty")

    seed_everything(get_seed(cfg, "rex"))

    device = get_device(cfg)
    model.eval().to(device)

    loader = stratified_subset(data, n_samples, seed=get_seed(cfg, "data"))

    # the dataset's image shape, e.g. ["N", 3, 224, 224] for CIFAR-100
    model_shape = ["N", *image_shape(cfg)]
    # "RGB" is ReX's only image mode; it masks every channel at a pixel, so it
    # works for one-channel images too
    rex = ReX(model, model_shape, device, "RGB")
    rex.args.minimum_confidence_threshold = cfg.rex_threshold
    rex.args.batch_size = cfg.rex_batch_size
    rex.args.mask_value = cfg.rex_mask_value  # set explicitly, so it's what measure.json records
    rex.args.seed = get_seed(cfg, "rex")

    # the measured images, in loader order, as indexes into the test set
    image_indices = loader.dataset.indices

    results = []
    image_rows = []

    correct = 0
    total = 0

    run = Path(results_folder).parent.parent
    profiler = (maybe_torch_profiler(cfg, device, run, f"measure_epoch_{epoch:03d}", measure=True)
                if torch_profile else maybe_torch_profiler(cfg, device, None, "measure"))
    rex_seconds = confidence_seconds = 0.0
    measure_start = time.perf_counter()

    with profiler:
        for batch_x, batch_y in loader:
            for x, y in zip(batch_x, batch_y):
                # x is one image, [C, H, W]; the model and ReX take a batch, [1, C, H, W]
                x = x.to(device, non_blocking=True)
                y = y.to(device)
                x_batch = x.unsqueeze(0)

                d = Data(
                    # only used if ReX saves or draws the image; the explanation uses d.data
                    input=tensor_to_pil(x, mean=cfg.norm_mean, std=cfg.norm_std),
                    model_shape=model_shape,
                    device=device,
                    mode="RGB",
                    process=False,
                )

                d.data = x_batch
                rex.data = d

                image_start = time.perf_counter()
                search = profiler.region("rex_search")
                search.__enter__()
                rex.set_target()

                pred_class = int(rex.data.target.classification)
                true_class = int(y.item())
                is_correct = pred_class == true_class

                correct += int(is_correct)
                total += 1

                rex.calculate_responsibility()
                rex.generate_explanation_object()
                rex.extract_sufficient_explanation()

                mask = rex.explanation.sufficiency_mask
                size = torch.count_nonzero(mask).item() / mask.numel()
                search.__exit__(None, None, None)
                rex_seconds += time.perf_counter() - image_start

                results.append(
                    (size, true_class, pred_class, is_correct)
                )

                # the model's confidence on the full image (eval mode: no randomness,
                # so this can't change ReX's results)
                confidence_start = time.perf_counter()
                with torch.no_grad(), profiler.region("confidence"):
                    probs = torch.softmax(model(x_batch).float(), dim=1)[0]
                entropy = -(probs * torch.log(probs.clamp_min(1e-12))).sum().item()
                confidence_seconds += time.perf_counter() - confidence_start
                profiler.step()

                image_rows.append({
                    "idx": idx,
                    "image": image_indices[total - 1],
                    "true_class": true_class,
                    "pred_class": pred_class,
                    "is_junk": true_class == cfg.ood_label,
                    "correct": is_correct,
                    "size": size,
                    "p_junk": probs[cfg.ood_label].item(),
                    "entropy": entropy,
                })

                if total % 10 == 0:
                    sizes = [r[0] for r in results]

                    print("mean:", sum(sizes) / len(sizes))
                    print(
                        "stdev:",
                        statistics.stdev(sizes)
                        if len(sizes) > 1
                        else 0.0,
                    )
                    print("accuracy:", correct / total)


    if cfg.profile == "timers":
        record = {
            "phase": "measure",
            "epoch": epoch,
            "results": Path(results_folder).name,
            "images": total,
            "rex_s": round(rex_seconds, 3),
            "confidence_s": round(confidence_seconds, 3),
            "total_s": round(time.perf_counter() - measure_start, 3),
            "rex_s_per_image": round(rex_seconds / total, 4) if total else None,
        }
        append_jsonl(logs_dir(run) / "timings.jsonl", record)
        print(f"  timers: ReX {record['rex_s']}s ({record['rex_s_per_image']}s per image), "
              f"confidence pass {record['confidence_s']}s, total {record['total_s']}s")

    sizes = [r[0] for r in results]

    
    # Results shape: (size, true_class, pred_class, is_correct)
    rows = []
    for cls in sorted(set(r[1] for r in results)):
        cls_rows = [r for r in results if r[1] == cls]

        cls_sizes = [r[0] for r in cls_rows]
        cls_correct = sum(1 for r in cls_rows if r[3])
        cls_total = len(cls_rows)

        rows.append(
            {
                "idx": idx,
                "class": cls,
                "mean": sum(cls_sizes) / len(cls_sizes),
                "stdev": (
                    statistics.stdev(cls_sizes)
                    if len(cls_sizes) > 1
                    else 0.0
                ),
                "accuracy": cls_correct / cls_total,
                "correct": cls_correct,
                "total": cls_total,
            }
        )

    write_csv(image_rows, per_image_path(results_folder, epoch))
    write_csv(rows, results_path(results_folder, epoch))