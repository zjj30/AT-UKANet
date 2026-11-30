from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch
import torch.nn as nn


PROJECT = Path(__file__).resolve().parents[1]
ROLLING_ROOT = PROJECT / 'third_party' / 'Rolling-Unet'
ROLLING_COMMIT = '8a43d40c218917e454c0584a853757e3a2cf9c80'


def _load_rolling_archs():
    """Load the pinned official source without resolving its generic utils import locally."""
    utils_path = ROLLING_ROOT / 'utils.py'
    archs_path = ROLLING_ROOT / 'archs.py'
    if not utils_path.is_file() or not archs_path.is_file():
        raise FileNotFoundError(f'Pinned Rolling-Unet source is missing under {ROLLING_ROOT}')

    utils_spec = importlib.util.spec_from_file_location('_rolling_unet_official_utils', utils_path)
    utils_module = importlib.util.module_from_spec(utils_spec)
    utils_spec.loader.exec_module(utils_module)
    previous_utils = sys.modules.get('utils')
    try:
        sys.modules['utils'] = utils_module
        archs_spec = importlib.util.spec_from_file_location('_rolling_unet_official_archs', archs_path)
        archs_module = importlib.util.module_from_spec(archs_spec)
        archs_spec.loader.exec_module(archs_module)
    finally:
        if previous_utils is None:
            sys.modules.pop('utils', None)
        else:
            sys.modules['utils'] = previous_utils
    return archs_module


class CanonicalUNet(nn.Module):
    """Ronneberger-style U-Net for complexity measurement only.

    Four downsample stages, channel widths 64-128-256-512-1024, bilinear
    upsampling plus 3x3 double convolutions. This is the conventional medical
    imaging instantiation; it is not a re-run of the manuscript's historical
    U-Net table and must be labelled as complexity-only.
    """

    def __init__(self, in_channels: int = 3, num_classes: int = 1, base: int = 64):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
            )

        self.enc1 = block(in_channels, base)
        self.enc2 = block(base, base * 2)
        self.enc3 = block(base * 2, base * 4)
        self.enc4 = block(base * 4, base * 8)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = block(base * 8, base * 16)
        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, 2, stride=2)
        self.dec4 = block(base * 16, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec3 = block(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = block(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = block(base * 2, base)
        self.head = nn.Conv2d(base, num_classes, 1)

    def forward(self, inputs):
        e1 = self.enc1(inputs)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        x = self.bottleneck(self.pool(e4))
        x = self.dec4(torch.cat([self.up4(x), e4], dim=1))
        x = self.dec3(torch.cat([self.up3(x), e3], dim=1))
        x = self.dec2(torch.cat([self.up2(x), e2], dim=1))
        x = self.dec1(torch.cat([self.up1(x), e1], dim=1))
        return self.head(x)


class OfficialRollingUNetL(nn.Module):
    """Thin interface adapter around the pinned official Rolling_Unet_L class."""

    def __init__(self):
        super().__init__()
        archs = _load_rolling_archs()
        self.model = archs.Rolling_Unet_L(
            num_classes=1,
            input_channels=3,
            deep_supervision=False,
            img_size=256,
        )

    def forward(self, inputs):
        return self.model(inputs)

    def update_epoch(self, epoch):
        return None
