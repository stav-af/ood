"""Profiling: --profile none|timers|torch, --profile-steps N.

none    adds nothing to the training loop.
timers  per epoch: seconds waiting for data, in training steps and in evaluation,
        and images per second, appended to <run>/logs/timings.jsonl. Near-zero
        cost. If data wait is a large share, the GPU is starved: more
        --num-workers helps, model-side tuning doesn't.
torch   torch.profiler over --profile-steps training steps (after 1 skipped and
        2 warm-up steps, which include cuDNN autotuning and allocator growth),
        and over the first few measure images (at most 3). Writes a table of
        the costliest operations to <run>/profile/, plus, for training, a trace
        to open at ui.perfetto.dev. High overhead, so only a few steps.

py-spy needs no code: see the README. It sees Python (ReX's search loop), which
torch.profiler does not; torch.profiler sees operators and GPU kernels.
"""
import json
import time
from contextlib import nullcontext
from pathlib import Path

import torch

from src.config import Config

PROFILE_MODES = ("none", "timers", "torch")

# steps skipped, then warm-up steps, before torch.profiler records
_WAIT, _WARMUP = 1, 2

# measure: ReX runs thousands of small operations per image (an MNIST image
# gives a ~40 MB trace). Record at most this many images, without shapes,
# memory or a trace file: only the operator table. py-spy is the better tool
# for measure.
_MEASURE_MAX_IMAGES = 3


def logs_dir(run):
    return Path(run) / "logs"


def profile_dir(run):
    return Path(run) / "profile"


def append_jsonl(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


class _NoProfiler:
    """Stand-in when torch profiling is off: step() and region() do nothing."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def step(self):
        pass

    def region(self, name):
        return nullcontext()


class _TorchProfiler:
    """torch.profiler over a few steps; writes a trace and an operator table."""

    def __init__(self, cfg: Config, device, out_dir, name, measure=False):
        self.out_dir = Path(out_dir)
        self.name = name
        self.write_trace = not measure  # a measure trace is ~40 MB per MNIST image
        self.on_gpu = str(device).startswith("cuda")
        activities = [torch.profiler.ProfilerActivity.CPU]
        if self.on_gpu:
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        self.profiler = torch.profiler.profile(
            activities=activities,
            schedule=(
                torch.profiler.schedule(wait=0, warmup=1, repeat=1,
                                        active=min(cfg.profile_steps, _MEASURE_MAX_IMAGES))
                if measure else
                torch.profiler.schedule(wait=_WAIT, warmup=_WARMUP, active=cfg.profile_steps, repeat=1)
            ),
            on_trace_ready=self._write,
            record_shapes=not measure,
            profile_memory=not measure,
        )

    def _write(self, prof):
        self.out_dir.mkdir(parents=True, exist_ok=True)
        trace = self.out_dir / f"{self.name}_trace.json"
        if self.write_trace:
            prof.export_chrome_trace(str(trace))
        sort_by = "self_device_time_total" if self.on_gpu else "self_cpu_time_total"
        table = prof.key_averages().table(sort_by=sort_by, row_limit=20)
        (self.out_dir / f"{self.name}_ops.txt").write_text(table + "\n")
        print(f"\nProfile of {self.name} (sorted by {sort_by}):\n{table}")
        if self.write_trace:
            print(f"Trace: {trace} (open at https://ui.perfetto.dev)")

    def __enter__(self):
        self.profiler.__enter__()
        return self

    def __exit__(self, *exc):
        return self.profiler.__exit__(*exc)

    def step(self):
        self.profiler.step()

    def region(self, name):
        # labelled blocks, shown by name in the trace
        return torch.profiler.record_function(name)


def maybe_torch_profiler(cfg: Config, device, run, name, measure=False):
    """torch.profiler when --profile torch, otherwise a stand-in that does nothing.

    measure=True: at most a few images, without shapes or memory (see above).
    """
    if cfg.profile != "torch" or run is None:
        return _NoProfiler()
    return _TorchProfiler(cfg, device, profile_dir(run), name, measure=measure)


class EpochTimer:
    """Per-epoch wall-clock split for --profile timers. Does nothing otherwise.

    GPU work runs asynchronously, but loss.item() in every step waits for it, so
    the step time includes the GPU's work for that step.
    """

    def __init__(self, cfg: Config, run, phase):
        self.on = cfg.profile == "timers" and run is not None
        self.path = logs_dir(run) / "timings.jsonl" if self.on else None
        self.phase = phase

    def start_epoch(self):
        if not self.on:
            return
        self.data_wait = self.step_time = 0.0
        self.images = 0
        self.epoch_start = self.last_end = time.perf_counter()

    def batch_ready(self):
        if self.on:
            self.batch_start = time.perf_counter()
            self.data_wait += self.batch_start - self.last_end

    def step_done(self, images):
        if self.on:
            self.last_end = time.perf_counter()
            self.step_time += self.last_end - self.batch_start
            self.images += images

    def end_epoch(self, epoch, eval_seconds):
        if not self.on:
            return
        total = time.perf_counter() - self.epoch_start
        train = self.data_wait + self.step_time
        record = {
            "phase": self.phase,
            "epoch": epoch,
            "data_wait_s": round(self.data_wait, 3),
            "step_s": round(self.step_time, 3),
            "eval_s": round(eval_seconds, 3),
            "epoch_s": round(total, 3),
            "data_wait_share": round(self.data_wait / train, 3) if train else None,
            "images_per_s": round(self.images / train, 1) if train else None,
        }
        append_jsonl(self.path, record)
        print(f"  timers: data wait {record['data_wait_s']}s "
              f"({record['data_wait_share']:.0%} of training), steps {record['step_s']}s, "
              f"eval {record['eval_s']}s, {record['images_per_s']} images/s")
