"""Shared ResNet-18 and four-scale absolute differences.

The UPerNet decoder is adapted from the Hugging Face UPerNet implementation.
"""

from typing import List, Tuple, Union

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18


class UperNetConvModule(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Tuple[int, int]],
        padding: Union[int, Tuple[int, int], str] = 0,
        bias: bool = False,
        dilation: Union[int, Tuple[int, int]] = 1,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=padding,
            bias=bias,
            dilation=dilation,
        )
        self.batch_norm = nn.BatchNorm2d(out_channels)
        self.activation = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.batch_norm(self.conv(x)))


class UperNetPyramidPoolingBlock(nn.Module):
    def __init__(self, pool_scale: int, in_channels: int, channels: int) -> None:
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(pool_scale)
        self.conv = UperNetConvModule(in_channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pool(x))


class UperNetPyramidPoolingModule(nn.Module):
    def __init__(
        self,
        pool_scales: Tuple[int, ...],
        in_channels: int,
        channels: int,
        align_corners: bool,
    ) -> None:
        super().__init__()
        self.align_corners = align_corners
        self.blocks = nn.ModuleList(
            [
                UperNetPyramidPoolingBlock(pool_scale=s, in_channels=in_channels, channels=channels)
                for s in pool_scales
            ]
        )

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        return [
            F.interpolate(block(x), size=x.shape[2:], mode="bilinear", align_corners=self.align_corners)
            for block in self.blocks
        ]


def _init_conv(module):
    if isinstance(module, nn.Conv2d):
        nn.init.normal_(module.weight, 0.0, 0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def resize(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


class UperNetHead(nn.Module):
    def __init__(self, channels):
        super().__init__()
        width = 128
        self.classifier = nn.Conv2d(width, 2, 1)
        scales = (1, 2, 3, 6)
        self.psp_modules = UperNetPyramidPoolingModule(scales, channels[-1], width, False)
        self.bottleneck = UperNetConvModule(channels[-1] + len(scales) * width, width, 3, padding=1)
        self.lateral_convs = nn.ModuleList()
        self.fpn_convs = nn.ModuleList()
        for c in channels[:-1]:
            self.lateral_convs.append(UperNetConvModule(c, width, 1))
            self.fpn_convs.append(UperNetConvModule(width, width, 3, padding=1))
        self.fpn_bottleneck = UperNetConvModule(len(channels) * width, width, 3, padding=1)
        self.apply(_init_conv)

    def forward(self, features, size):
        laterals = [conv(x) for conv, x in zip(self.lateral_convs, features)]
        deep = features[-1]
        laterals.append(self.bottleneck(torch.cat([deep] + self.psp_modules(deep), dim=1)))
        for i in range(len(laterals) - 1, 0, -1):
            laterals[i - 1] = laterals[i - 1] + resize(laterals[i], laterals[i - 1].shape[-2:])

        pyramid = [conv(x) for conv, x in zip(self.fpn_convs, laterals)] + [laterals[-1]]
        aligned = [pyramid[0]] + [resize(x, pyramid[0].shape[-2:]) for x in pyramid[1:]]
        context = self.fpn_bottleneck(torch.cat(aligned, dim=1))
        return resize(self.classifier(context), size)


class AbsoluteDifferenceNet(nn.Module):
    """Return a one-element list containing full-resolution two-class logits."""

    channels = (64, 128, 256, 512)

    def __init__(self, pretrained=True):
        super().__init__()
        encoder = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.layer0 = nn.Sequential(encoder.conv1, encoder.bn1, encoder.relu, encoder.maxpool)
        self.layer1, self.layer2 = encoder.layer1, encoder.layer2
        self.layer3, self.layer4 = encoder.layer3, encoder.layer4
        self.decoder = UperNetHead(self.channels)

    def encode(self, image):
        x = self.layer0(image)
        features = []
        for layer in (self.layer1, self.layer2, self.layer3, self.layer4):
            x = layer(x)
            features.append(x)
        return features

    def forward(self, a, b):
        if a.shape != b.shape or a.ndim != 4 or a.shape[1] != 3:
            raise ValueError("Expected paired RGB tensors with equal [B, 3, H, W] shape")
        if any(dim < 64 or dim % 32 for dim in a.shape[-2:]):
            raise ValueError("H and W must be multiples of 32 and at least 64")
        differences = [torch.abs(x - y) for x, y in zip(self.encode(a), self.encode(b))]
        return [self.decoder(differences, a.shape[-2:])]
