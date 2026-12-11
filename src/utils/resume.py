"""What training needs to carry on after its last finished epoch, as if never stopped.

resume.pt (written by runs.save_resume) holds the model, optimizer, scheduler and
gradient scaler, the epoch, every random generator's state and the loaders'
generators: a loader's generator decides each epoch's shuffle order and the
seeds its workers' augmentations start from, so restoring it gives the next
epoch the same images, in the same order, with the same augmentations.
"""
import random

import numpy as np
import torch

# resume.pt's layout; another version is not resumed from, the run restarts
RESUME_VERSION = 1


def _rng_states():
    # numpy's state as plain values and a tensor, so it loads with weights_only=True
    _, key, pos, has_gauss, gauss = np.random.get_state(legacy=True)
    return {
        "python": random.getstate(),
        "numpy": {"key": torch.from_numpy(key.astype(np.int64)), "pos": pos,
                  "has_gauss": has_gauss, "gauss": gauss},
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng(states):
    random.setstate(states["python"])
    n = states["numpy"]
    np.random.set_state(("MT19937", n["key"].numpy().astype(np.uint32), n["pos"],
                         n["has_gauss"], n["gauss"]))
    torch.set_rng_state(states["torch"])
    cuda = states["cuda"]
    if cuda is not None and torch.cuda.is_available():
        if len(cuda) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda)
        else:
            print(f"warning: saved with {len(cuda)} GPUs, resuming on {torch.cuda.device_count()}: "
                  "GPU random numbers (dropout) start afresh")


def capture_state(*, epoch, model, optimizer, scheduler, scaler, loaders, settings_hash, git_commit):
    """Everything needed to train epoch + 1 onwards. Call at the very end of an epoch."""
    return {
        "version": RESUME_VERSION,
        "epoch": epoch,
        "settings_hash": settings_hash,
        "git_commit": git_commit,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "loader_generators": [loader.generator.get_state() for loader in loaders],
        "rng": _rng_states(),
    }


def restore_state(state, *, model, optimizer, scheduler, scaler, loaders):
    """Put back what capture_state saved. Call just before the first resumed epoch,
    after anything else that draws random numbers (building the model, loading data)."""
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])  # moves its state to the parameters' device
    scheduler.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])
    for loader, generator_state in zip(loaders, state["loader_generators"], strict=True):
        loader.generator.set_state(generator_state)
    _restore_rng(state["rng"])
