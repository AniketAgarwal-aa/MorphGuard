"""Frequency-domain forensic branch for AFFNet.

Extracts 2D FFT log-magnitude spectra and high-pass spatial residuals from
RGB face crops and encodes them into a compact forensic embedding.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FrequencyBranch(nn.Module):
    """Lightweight CNN encoder over 2D FFT log-magnitude + high-pass residual."""

    def __init__(self, out_dim: int = 128) -> None:
        super().__init__()
        # Input channels: 3 (RGB high-pass residual) + 1 (luminance FFT log-magnitude) = 4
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

    @staticmethod
    def compute_frequency_maps(x_rgb: torch.Tensor) -> torch.Tensor:
        """Compute [B, 4, H, W] high-pass residual + centered FFT log-magnitude."""
        # High-pass spatial residual (input minus 5x5 local mean)
        local_mean = F.avg_pool2d(x_rgb, kernel_size=5, stride=1, padding=2)
        hp_res = x_rgb - local_mean

        # Luminance 2D FFT log-magnitude (normalized per-sample)
        luma = 0.299 * x_rgb[:, 0:1] + 0.587 * x_rgb[:, 1:2] + 0.114 * x_rgb[:, 2:3]
        fft = torch.fft.fft2(luma, norm="ortho")
        fft_shift = torch.fft.fftshift(fft, dim=(-2, -1))
        mag = torch.log1p(torch.abs(fft_shift))
        mag = mag / (mag.amax(dim=(-2, -1), keepdim=True) + 1e-6)
        return torch.cat([hp_res, mag], dim=1)

    def forward(self, x_rgb: torch.Tensor) -> torch.Tensor:
        freq_in = self.compute_frequency_maps(x_rgb)
        return self.encoder(freq_in).flatten(1)
