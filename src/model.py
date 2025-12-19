from __future__ import annotations

from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

try:
    from torchvision.models.vision_transformer import VisionTransformer
except Exception:  # pragma: no cover
    VisionTransformer = None


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class ResNet18Small(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.in_planes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)
        self.linear = nn.Linear(512 * BasicBlock.expansion, num_classes)

    def _make_layer(self, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(BasicBlock(self.in_planes, planes, s))
            self.in_planes = planes * BasicBlock.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.adaptive_avg_pool2d(out, output_size=1)
        out = out.view(out.size(0), -1)
        out = self.linear(out)
        return out


def build_resnet18(num_classes: int = 10, img_size: int = 32):
    """
    若 img_size<=64，使用无首层 7x7 conv / maxpool 的 CIFAR 风格 ResNet18；
    否则直接用 torchvision 的 resnet18 并调整分类头。
    """
    if img_size <= 64:
        return ResNet18Small(num_classes=num_classes)
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def build_densenet121(num_classes: int = 10, cifar_like: bool = True):
    """
    densenet121，如果 cifar_like 则去掉首层大核卷积和池化。
    """
    model = models.densenet121(weights=None, num_classes=num_classes)
    if cifar_like:
        # 替换为小核
        model.features.conv0 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.features.pool0 = nn.Identity()
    return model


def build_vit(
    num_classes: int,
    img_size: int,
    patch_size: int | None = None,
    embed_dim: int = 768,
    depth: int = 12,
    num_heads: int = 12,
    mlp_ratio: float = 4.0,
    dropout: float = 0.0,
    attention_dropout: float = 0.0,
):
    """
    Vision Transformer (ViT) for classification.
    - For Imagenette/ImageNet-style: img_size=224, patch_size=16 is typical.
    - For CIFAR (32x32), consider patch_size=4 or 8.
    """
    if patch_size is None:
        # Reasonable defaults by resolution:
        # - 32 -> 4 (64 tokens)
        # - 64 -> 8 (64 tokens)
        # - 224 -> 16 (196 tokens)
        if img_size <= 32:
            patch_size = 4
        elif img_size <= 64:
            patch_size = 8
        else:
            patch_size = 16
    if img_size % patch_size != 0:
        raise ValueError(f"img_size ({img_size}) must be divisible by patch_size ({patch_size})")

    if VisionTransformer is None:
        # Fallback: torchvision preset (fixed to 224/16 in older versions)
        if img_size != 224 or patch_size != 16:
            raise RuntimeError(
                "This torchvision version does not expose VisionTransformer; "
                "only supports ViT with img_size=224 and patch_size=16 via models.vit_b_16."
            )
        model = models.vit_b_16(weights=None)
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
        return model

    return VisionTransformer(
        image_size=img_size,
        patch_size=patch_size,
        num_layers=depth,
        num_heads=num_heads,
        hidden_dim=embed_dim,
        mlp_dim=int(embed_dim * mlp_ratio),
        dropout=dropout,
        attention_dropout=attention_dropout,
        num_classes=num_classes,
        representation_size=None,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
    )
