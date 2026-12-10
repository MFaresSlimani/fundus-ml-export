"""Model loading.

``TinyUNet`` is a small reference network used for tests and CI, so the pipeline can be
checked without real weights. To export your own model, pass ``--arch package.module:ClassName``
and ``--checkpoint path.pt`` to the CLI.
"""

from __future__ import annotations

import importlib
from pathlib import Path

import torch
from torch import nn


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class TinyUNet(nn.Module):
    """3-level U-Net. Outputs vessel probabilities (sigmoid applied inside, so exported graphs match the app)."""

    def __init__(self, in_ch: int = 3, base: int = 8) -> None:
        super().__init__()
        self.enc1 = _block(in_ch, base)
        self.enc2 = _block(base, base * 2)
        self.mid = _block(base * 2, base * 4)
        self.pool = nn.MaxPool2d(2)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = _block(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = _block(base * 2, base)
        self.head = nn.Conv2d(base, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        m = self.mid(self.pool(e2))
        d2 = self.dec2(torch.cat([self.up2(m), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return torch.sigmoid(self.head(d1))


def load_model(arch: str | None = None, checkpoint: str | Path | None = None) -> nn.Module:
    """Build ``arch`` ("module:Class") or TinyUNet, optionally loading a state dict."""
    if arch:
        module_name, _, cls_name = arch.partition(":")
        if not cls_name:
            raise ValueError("--arch must look like 'package.module:ClassName'")
        model = getattr(importlib.import_module(module_name), cls_name)()
    else:
        model = TinyUNet()
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state)
    return model.eval()
