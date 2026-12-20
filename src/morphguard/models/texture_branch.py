"""Multi-scale texture & residual forensic branch for AFFNet.

Uses fixed SRM-inspired high-pass kernels and gradient magnitude maps to
capture micro-texture blending artifacts without relying solely on raw blur.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TextureBranch(nn.Module):
    """Multi-scale high-pass & gradient-magnitude CNN branch."""

    def __init__(self, out_dim: int = 128) -> None:
        super().__init__()
        # Fixed 3-filter bank: Laplacian, Horizontal Sobel, Vertical Sobel
        lap = torch.tensor([[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]])
        gx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 4.0
        gy = gx.t()
        bank = torch.stack([lap, gx, gy], dim=0).unsqueeze(1)  # [3, 1, 3, 3]
        self.register_buffer("filter_bank", bank)

        self.encoder = nn.Sequential(
            nn.Conv2d(4, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(48, 96, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(96, out_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.out_dim = out_dim

    def compute_texture_maps(self, x_rgb: torch.Tensor) -> torch.Tensor:
        luma = 0.299 * x_rgb[:, 0:1] + 0.587 * x_rgb[:, 1:2] + 0.114 * x_rgb[:, 2:3]
        resp = F.conv2d(luma, self.filter_bank, padding=1)  # [B, 3, H, W]
        grad_mag = torch.sqrt(resp[:, 1:2] ** 2 + resp[:, 2:3] ** 2 + 1e-6)
        # Instance-normalize per sample so overall sharpness doesn't dominate linearly
        maps = torch.cat([resp, grad_mag], dim=1)
        mean = maps.mean(dim=(-2, -1), keepdim=True)
        std = maps.std(dim=(-2, -1), keepdim=True) + 1e-5
        return (maps - mean) / std

    def forward(self, x_rgb: torch.Tensor) -> torch.Tensor:
        tex_in = self.compute_texture_maps(x_rgb)
        return self.encoder(tex_in).flatten(1)
