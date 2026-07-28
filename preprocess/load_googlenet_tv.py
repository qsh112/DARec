"""Load torchvision GoogLeNet with local weights when available."""
import os

import torch
import torchvision.models as models

from model_paths import GOOGLENET_WEIGHTS, TORCH_HOME


def load_torchvision_googlenet():
    os.environ.setdefault("TORCH_HOME", str(TORCH_HOME))
    net = models.googlenet(weights=None)
    if GOOGLENET_WEIGHTS.exists():
        state_dict = torch.load(GOOGLENET_WEIGHTS, map_location="cpu")
        net.load_state_dict(state_dict)
    else:
        net = models.googlenet(weights=models.GoogLeNet_Weights.IMAGENET1K_V1)
    net.eval()
    return net


def imagenet_classes():
    return models.GoogLeNet_Weights.IMAGENET1K_V1.meta["categories"]
