import torch
from torch import nn
from src.config import Config

class MnistModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_stack = nn.Sequential(
                nn.Flatten(), # flatten inputs into single vector
                nn.Linear(in_features=(28*28), out_features=128),
                nn.ReLU(),
                nn.Linear(in_features=128, out_features=Config.num_classes),
            )
        
    def forward(self, x: torch.Tensor):
        return self.layer_stack(x)
  
