
import timm
import torch

from src.utils.naming import pretrained_model_location, model_location
from src.config import Config
from src.utils.device import get_device


def load_model(cfg: Config, model=None, epoch=0):
    if model is None:
        model = cfg.model

    device = get_device(cfg)
    
    print(f"Loading {model} at checkpoint {epoch}")
    location = pretrained_model_location(cfg) if epoch == 0 else model_location(cfg, epoch)

    model = timm.create_model(model, pretrained=True, num_classes=cfg.num_classes)
    state = torch.load(location, map_location = "cpu", weights_only=False)
    
    model.load_state_dict(state)
    model.to(device)

    return model