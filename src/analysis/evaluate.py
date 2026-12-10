import torch
import statistics
from torch.utils.data import DataLoader
import csv
import time
from pathlib import Path

from rex_xai.lib import ReX
from rex_xai.input.input_data import Data

from src.data import get_measure_mix, image_shape, stratified_subset
from src.config import Config
from src.utils.device import allowed_cpus, get_device
from src.utils.load import load_model
from src.utils.naming import (list_checkpoints, per_image_path, results_dir, results_path, run_dir,
                              run_of_results)
from src.utils.profiling import append_jsonl, logs_dir, maybe_torch_profiler
from src.utils.runs import start_run, write_atomic
from src.utils.seed import seed_everything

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
    if not rows:
        raise ValueError(f"no rows to write to {path}: no images were measured")

    def write(tmp):
        with open(tmp, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    write_atomic(path, write)


def _make_rex(cfg: Config, model, device):
    """A ReX explainer for model, set up from cfg. Returns (rex, model_shape)."""
    # the dataset's image shape, e.g. ["N", 3, 224, 224] for CIFAR-100
    model_shape = ["N", *image_shape(cfg)]
    # "RGB" is ReX's only image mode; it masks every channel at a pixel, so it
    # works for one-channel images too
    rex = ReX(model, model_shape, device, "RGB")
    rex.args.minimum_confidence_threshold = cfg.rex_threshold
    rex.args.batch_size = cfg.rex_batch_size
    rex.args.mask_value = cfg.rex_mask_value  # set explicitly, so it's what measure.json records
    rex.args.seed = cfg.rex_seed
    return rex, model_shape


def _explain_one(cfg: Config, model, rex, model_shape, x, y, device, profiler):
    """Explain one image x ([C, H, W]) with true label y. Returns its per-image row
    (without idx and image) plus the seconds spent in ReX and in the confidence pass.

    ReX reseeds its random generators at every search iteration (rex_seed +
    iteration), so the result doesn't depend on which images came before: the
    same image gives the same row in one process or spread over --rex-workers.
    """
    # x is one image, [C, H, W]; the model and ReX take a batch, [1, C, H, W]
    x = x.to(device, non_blocking=True)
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
    with profiler.region("rex_search"):
        rex.set_target()

        pred_class = int(rex.data.target.classification)
        true_class = int(y)
        is_correct = pred_class == true_class

        rex.calculate_responsibility()
        rex.generate_explanation_object()
        rex.extract_sufficient_explanation()

        # explanation size: the share of the image the sufficient explanation keeps
        mask = rex.explanation.sufficiency_mask
        size = torch.count_nonzero(mask).item() / mask.numel()
    rex_seconds = time.perf_counter() - image_start

    # the model's confidence on the full image (eval mode: no randomness,
    # so this can't change ReX's results)
    confidence_start = time.perf_counter()
    with torch.no_grad(), profiler.region("confidence"):
        probs = torch.softmax(model(x_batch).float(), dim=1)[0]
    entropy = -(probs * torch.log(probs.clamp_min(1e-12))).sum().item()
    confidence_seconds = time.perf_counter() - confidence_start

    row = {
        "true_class": true_class,
        "pred_class": pred_class,
        "is_junk": true_class == cfg.ood_label,
        "correct": is_correct,
        "size": size,
        "p_junk": probs[cfg.ood_label].item(),
        "entropy": entropy,
    }
    return row, rex_seconds, confidence_seconds


def _progress(image_rows):
    sizes = [r["size"] for r in image_rows]
    print("mean:", sum(sizes) / len(sizes))
    print("stdev:", statistics.stdev(sizes) if len(sizes) > 1 else 0.0)
    print("accuracy:", sum(r["correct"] for r in image_rows) / len(image_rows))


def _write_results(cfg: Config, image_rows, results_folder, epoch, timing):
    """Write the per-image and per-class CSVs, and the timers record if on.

    image_rows are in measure order and already carry idx and image.
    timing: dict with rex_s, confidence_s, total_s and workers.
    """
    idx = str(epoch)
    run = run_of_results(results_folder)

    if cfg.profile == "timers":
        total = len(image_rows)
        record = {
            "phase": "measure",
            "epoch": epoch,
            "results": Path(results_folder).name,
            "images": total,
            "workers": timing["workers"],
            # with several workers, rex_s adds up every worker's time, so it can
            # exceed total_s (wall clock)
            "rex_s": round(timing["rex_s"], 3),
            "confidence_s": round(timing["confidence_s"], 3),
            "total_s": round(timing["total_s"], 3),
            "rex_s_per_image": round(timing["rex_s"] / total, 4) if total else None,
        }
        append_jsonl(logs_dir(run) / "timings.jsonl", record)
        print(f"  timers: ReX {record['rex_s']}s ({record['rex_s_per_image']}s per image, "
              f"{record['workers']} worker(s)), confidence pass {record['confidence_s']}s, "
              f"wall {record['total_s']}s")

    # per class, from the per-image rows in measure order
    rows = []
    for cls in sorted(set(r["true_class"] for r in image_rows)):
        cls_rows = [r for r in image_rows if r["true_class"] == cls]

        cls_sizes = [r["size"] for r in cls_rows]
        cls_correct = sum(1 for r in cls_rows if r["correct"])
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


def measure(cfg: Config, model, data, results_folder, epoch, torch_profile=False):
    """Measure one checkpoint in this process; write its per-image and per-class
    CSVs into results_folder. (--rex-workers > 1 uses measure_parallel instead.)

    --profile timers logs ReX and model time for this checkpoint; with
    torch_profile and --profile torch, torch.profiler records its first images.
    """
    idx = str(epoch)

    if len(data) == 0:
        raise ValueError("Dataset is empty")

    seed_everything(cfg.rex_seed)

    device = get_device(cfg)
    model.eval()  # load_model has already put it on device

    loader = stratified_subset(data, cfg.test_size, seed=cfg.data_seed)
    rex, model_shape = _make_rex(cfg, model, device)

    # the measured images, in loader order, as indexes into the test set
    image_indices = loader.dataset.indices

    image_rows = []
    rex_seconds = confidence_seconds = 0.0
    measure_start = time.perf_counter()

    run = run_of_results(results_folder)
    profiler = (maybe_torch_profiler(cfg, device, run, f"measure_epoch_{epoch:03d}", measure=True)
                if torch_profile else maybe_torch_profiler(cfg, device, None, "measure"))

    with profiler:
        for batch_x, batch_y in loader:
            for x, y in zip(batch_x, batch_y):
                row, rex_s, confidence_s = _explain_one(
                    cfg, model, rex, model_shape, x, y, device, profiler)
                rex_seconds += rex_s
                confidence_seconds += confidence_s
                profiler.step()

                image_rows.append({"idx": idx, "image": image_indices[len(image_rows)], **row})
                if len(image_rows) % 10 == 0:
                    _progress(image_rows)

    _write_results(cfg, image_rows, results_folder, epoch, {
        "workers": 1, "rex_s": rex_seconds, "confidence_s": confidence_seconds,
        "total_s": time.perf_counter() - measure_start,
    })


# ---------------------------------------------------------------------------
# --rex-workers N: the measured images split across N processes
#
# Each worker builds the test images once (in _worker_init), then for every
# checkpoint loads that checkpoint itself and explains its share of the images.
# Processes are started with "spawn" (fork is unsafe once CUDA is in use).
# ---------------------------------------------------------------------------

_WORKER = {}


def _worker_init(cfg: Config, workers):
    # split this job's cores between the workers, instead of each taking them all
    torch.set_num_threads(max(1, allowed_cpus() // workers))
    mix_test = get_measure_mix(cfg)
    _WORKER["cfg"] = cfg
    # the same images, in the same order, as measure's stratified loader
    _WORKER["images"] = stratified_subset(mix_test, cfg.test_size, seed=cfg.data_seed).dataset
    _WORKER["checkpoint"] = None


def _worker_image_count(_):
    return len(_WORKER["images"])


def _worker_explain(task):
    """Explain the images at positions; returns (position, test-set index, row, rex_s, confidence_s)."""
    checkpoint, positions = task
    cfg = _WORKER["cfg"]
    device = get_device(cfg)

    if _WORKER["checkpoint"] != checkpoint:
        model = load_model(cfg, checkpoint)
        model.eval()
        _WORKER["model"] = model
        _WORKER["rex"], _WORKER["model_shape"] = _make_rex(cfg, model, device)
        _WORKER["checkpoint"] = checkpoint

    seed_everything(cfg.rex_seed)
    no_profiler = maybe_torch_profiler(cfg, device, None, "measure")

    images = _WORKER["images"]
    out = []
    for pos in positions:
        x, y = images[pos]
        row, rex_s, confidence_s = _explain_one(
            cfg, _WORKER["model"], _WORKER["rex"], _WORKER["model_shape"], x, y, device, no_profiler)
        out.append((pos, images.indices[pos], row, rex_s, confidence_s))
    return out


def start_rex_workers(cfg: Config, workers):
    """A pool of workers processes ready to measure. Use as a context manager."""
    import torch.multiprocessing as mp

    return mp.get_context("spawn").Pool(
        workers, initializer=_worker_init, initargs=(cfg, workers))


def measure_parallel(cfg: Config, pool, workers, checkpoint, results_folder, epoch):
    """Like measure, with the images split across the pool's workers.

    Rows are put back in measure order, so the files match a one-process run.
    Only the workers build the images; this process gets their test-set indices
    back with the rows.
    """
    measure_start = time.perf_counter()

    n_images = pool.map(_worker_image_count, [None])[0]  # every worker holds the same images
    if n_images == 0:
        raise ValueError("Dataset is empty")
    positions = list(range(n_images))
    # interleaved, so every worker gets a similar mix of easy and hard images
    chunks = [positions[i::workers] for i in range(workers) if positions[i::workers]]

    parts = pool.map(_worker_explain, [(str(checkpoint), chunk) for chunk in chunks])
    done = sorted((item for part in parts for item in part), key=lambda item: item[0])

    idx = str(epoch)
    image_rows = [{"idx": idx, "image": image, **row} for _, image, row, _, _ in done]
    _progress(image_rows)

    _write_results(cfg, image_rows, results_folder, epoch, {
        "workers": workers,
        "rex_s": sum(item[3] for item in done),
        "confidence_s": sum(item[4] for item in done),
        "total_s": time.perf_counter() - measure_start,
    })


def measure_run(cfg: Config):
    """The measure task: every checkpoint of the train run not yet measured with these settings."""
    run = run_dir(cfg)
    results = results_dir(cfg, run)
    # checks the run and results/<name>/measure.json; --overwrite empties the folder
    start_run(run, cfg, "measure", results=results)

    # every checkpoint the run saved, 0 (the starting weights) to the last,
    # except those already measured with these settings
    todo = []
    for epoch, checkpoint in list_checkpoints(run):
        if results_path(results, epoch).exists() and per_image_path(results, epoch).exists():
            print(f"Checkpoint {epoch} already measured: skipping")
        else:
            todo.append((epoch, checkpoint))

    if not todo:
        print(f"Every checkpoint in {run} is already measured in {results.name}")
        return

    # no more workers than images: an idle worker would still build the data
    workers = min(cfg.rex_workers, cfg.test_size)
    if workers > 1:
        if cfg.profile == "torch":
            print("--profile torch: measure is not profiled with --rex-workers > 1 "
                  "(only training is); use --rex-workers 1 to profile measure")
        # one pool for every checkpoint: each worker builds the images once
        with start_rex_workers(cfg, workers) as pool:
            for epoch, checkpoint in todo:
                measure_parallel(cfg, pool, workers, checkpoint, results, epoch)
        return

    # built once: the data seed fixes which images are in it, so every
    # checkpoint is measured on the same images
    mix_test = get_measure_mix(cfg)
    device = get_device(cfg)
    for i, (epoch, checkpoint) in enumerate(todo):
        model = load_model(cfg, checkpoint)
        # --profile torch records only the first checkpoint measured
        measure(cfg, model, mix_test, results, epoch, torch_profile=(i == 0))

        del model
        if device == "cuda":
            torch.cuda.empty_cache()
