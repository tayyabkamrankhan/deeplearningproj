"""Classifier (Assignment 02, Section 3.2) and test-time BN adaptation (Assignment 03).

Input 224x224x3 -> ResNet backbone (ImageNet weights) -> Dropout 0.5 -> Linear -> 512
-> BatchNorm -> ReLU -> Dropout 0.3 -> Linear -> num_classes.
"""
import argparse

import torch
import torch.nn as nn
import torchvision

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class PestClassifier(nn.Module):
    def __init__(self, arch="resnet50", num_classes=82, pretrained=True, hidden=512, d1=0.5, d2=0.3):
        super().__init__()
        weights = "DEFAULT" if pretrained else None
        backbone = getattr(torchvision.models, arch)(weights=weights)
        feat = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.head = nn.Sequential(
            nn.Dropout(d1), nn.Linear(feat, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True),
            nn.Dropout(d2), nn.Linear(hidden, num_classes))
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1) * 255.0)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1) * 255.0)

    def forward(self, x):
        """x: uint8 or float tensor (N, 3, H, W) in 0..255; normalisation happens on the GPU."""
        x = (x.float() - self.mean) / self.std
        return self.head(self.backbone(x))


def build_model(cfg, num_classes):
    m = cfg["model"]
    return PestClassifier(m["arch"], num_classes, m.get("pretrained", True), m["head_hidden"],
                          m["dropout1"], m["dropout2"])


def count_params(model):
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def adapt_batchnorm(model, batches, device):
    """AdaBN (Li et al., 2018): re-estimate BN running statistics on unlabeled target
    images. No weights or labels are used. `batches` yields uint8 (N,3,H,W) tensors."""
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    model.eval()
    for bn in bns:
        bn.reset_running_stats()
        bn.momentum = None  # cumulative moving average over all target batches
        bn.train()
    for xb in batches:
        model(xb.to(device, non_blocking=True))
    model.eval()
    return model


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="resnet50")
    a = ap.parse_args()
    net = PestClassifier(a.arch, 82, pretrained=False)
    print(f"{a.arch} + head, 82 classes: {count_params(net):,} parameters")
