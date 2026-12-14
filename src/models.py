"""Model registry: MODELS[name](cfg) builds a model; other names go to timm."""
import math

import timm
from timm.models.vision_transformer import VisionTransformer
from torch import nn

from src.config import Config
from src.data import image_shape


class MnistMLP(nn.Module):
    """Michaela's MNIST MLP: flatten, 128 hidden units, ReLU, one output per class.

    Attribute names match her branch, so her checkpoints load.
    """

    def __init__(self, in_features, num_classes):
        super().__init__()
        self.layer_stack = nn.Sequential(
            nn.Flatten(),  # flatten inputs into a single vector
            nn.Linear(in_features=in_features, out_features=128),
            nn.ReLU(),
            nn.Linear(in_features=128, out_features=num_classes),
        )

    def forward(self, x):
        return self.layer_stack(x)


MODELS = {
    "mnist_mlp": lambda cfg: MnistMLP(math.prod(image_shape(cfg)), cfg.num_classes),
    "mnist_vit": lambda cfg: VisionTransformer(
        img_size =image_shape(cfg)[1], in_chans=image_shape(cfg)[0], num_classes=cfg.num_classes,
        patch_size=4, embed_dim=128, depth=6, num_heads=4, mlp_ratio=2.0
    )
}


def build_model(cfg: Config):
    """A fresh, untrained model: from MODELS, or timm for any other name."""
    if cfg.model in MODELS:
        return MODELS[cfg.model](cfg)
    return timm.create_model(cfg.model, pretrained=False, num_classes=cfg.num_classes)
