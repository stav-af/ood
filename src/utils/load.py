import torch

from src.config import Config
from src.models import build_model
from src.utils.device import get_device


def load_model(cfg: Config, checkpoint):
    """cfg.model with the weights saved in checkpoint, on cfg's device."""
    print(f"Loading {cfg.model} from {checkpoint}")

    # an untrained model (no downloaded weights): the checkpoint below replaces every weight
    model = build_model(cfg)
    # weights_only: a checkpoint here is a plain state_dict of tensors, and this
    # refuses anything that would run code while unpickling
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.to(get_device(cfg))
