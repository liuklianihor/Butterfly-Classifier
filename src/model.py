"""Model: ResNet18 with transfer learning (ImageNet weights)"""
import torch.nn as nn
from torchvision import models


def build_model(num_classes, pretrained=True):
    m = models.resnet18(weights="DEFAULT" if pretrained else None)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


def freeze_backbone(model, freeze: bool):
    """freeze=True: only the last layer (fc) is trained; False: the entire network is trained"""
    for p in model.parameters():
        p.requires_grad = not freeze
    if freeze:
        for p in model.fc.parameters():
            p.requires_grad = True


def gradcam_layer(model):
    return model.layer4[-1]
