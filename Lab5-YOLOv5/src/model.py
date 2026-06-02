from __future__ import annotations

import torch
from torch import nn


class Conv(nn.Module):
    def __init__(self, c1: int, c2: int, k: int = 1, s: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c1, c2, k, s, padding=k // 2, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Bottleneck(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        hidden = channels // 2
        self.cv1 = Conv(channels, hidden, 1)
        self.cv2 = Conv(hidden, channels, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.cv2(self.cv1(x))


class C3(nn.Module):
    def __init__(self, channels: int, repeats: int = 1):
        super().__init__()
        self.blocks = nn.Sequential(*[Bottleneck(channels) for _ in range(repeats)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)


class SPPF(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.cv1 = Conv(channels, channels // 2, 1)
        self.pool = nn.MaxPool2d(5, stride=1, padding=2)
        self.cv2 = Conv(channels * 2, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.cv1(x)
        y1 = self.pool(x)
        y2 = self.pool(y1)
        y3 = self.pool(y2)
        return self.cv2(torch.cat([x, y1, y2, y3], dim=1))


class TinyYOLOv5(nn.Module):
    """A compact YOLOv5-style single-scale detector for the lab dataset."""

    def __init__(self, num_classes: int = 2, anchors: int = 3):
        super().__init__()
        self.num_classes = num_classes
        self.anchors = anchors
        self.backbone = nn.Sequential(
            Conv(3, 32, 3, 2),
            Conv(32, 64, 3, 2),
            C3(64, 1),
            Conv(64, 128, 3, 2),
            C3(128, 2),
            SPPF(128),
        )
        self.neck = nn.Sequential(Conv(128, 128, 3), C3(128, 1))
        self.head = nn.Conv2d(128, anchors * (5 + num_classes), 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.head(self.neck(self.backbone(x)))
        b, _, h, w = y.shape
        y = y.view(b, self.anchors, 5 + self.num_classes, h, w)
        return y.permute(0, 1, 3, 4, 2).contiguous()

