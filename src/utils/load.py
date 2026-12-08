
from src.models import build_model
import torch

from src.config import Config
from src.utils.device import get_device


def load_model(cfg: Config, checkpoint):
    device = get_device(cfg)

    print(f"Loading {cfg.model} from {checkpoint}")

    # an untrained model (no downloaded weights): the checkpoint below replaces every weight
    model = build_model(cfg)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    
    model.load_state_dict(state)
    model.to(device)

    return model