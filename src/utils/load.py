
import timm
import torch

from src.config import Config
from src.utils.device import get_device


def load_model(cfg: Config, checkpoint):
    device = get_device(cfg)

    print(f"Loading {cfg.model} from {checkpoint}")

    # pretrained=False: every weight is replaced by the checkpoint below
    model = timm.create_model(cfg.model, pretrained=False, num_classes=cfg.num_classes)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    
    model.load_state_dict(state)
    model.to(device)

    return model