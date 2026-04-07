import os
import sys

import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

# segmentation.py lives at the repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from segmentation import MobileNetV3UNet


# Image pre-processing pipelines expected by each model
CLS_TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

SEG_TF = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


def load_segmentation_model(path: str, device: str) -> MobileNetV3UNet:
    model = MobileNetV3UNet(out_channels=1, pretrained=False).to(device)
    state = torch.load(path, map_location=device)
    try:
        model.load_state_dict(state)
    except Exception:
        if isinstance(state, dict) and "model" in state:
            model.load_state_dict(state["model"])
        else:
            raise
    model.eval()
    return model


def build_classification_model(device: str) -> nn.Module:
    m = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, 1)
    return m.to(device).eval()


def load_classification_weights(model: nn.Module, path: str, device: str) -> nn.Module:
    state = torch.load(path, map_location=device)
    try:
        model.load_state_dict(state)
    except Exception:
        if isinstance(state, dict) and "model" in state:
            model.load_state_dict(state["model"])
        else:
            raise
    model.eval()
    return model
