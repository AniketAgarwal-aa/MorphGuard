"""Quality-conditioned branch gating and feature fusion for AFFNet."""
from __future__ import annotations

import torch
import torch.nn as nn


class QualityConditionedFusion(nn.Module):
    """Learns soft branch attention weights conditioned on image quality descriptors."""

    def __init__(
        self,
        rgb_dim: int = 256,
        freq_dim: int = 128,
        tex_dim: int = 128,
        quality_dim: int = 4,
        fused_dim: int = 256,
    ) -> None:
        super().__init__()
        self.rgb_norm = nn.LayerNorm(rgb_dim)
        self.freq_norm = nn.LayerNorm(freq_dim)
        self.tex_norm = nn.LayerNorm(tex_dim)

        self.gate_mlp = nn.Sequential(
            nn.Linear(quality_dim, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 3),
            nn.Sigmoid(),
        )

        total_dim = rgb_dim + freq_dim + tex_dim
        self.proj = nn.Sequential(
            nn.Linear(total_dim, fused_dim),
            nn.LayerNorm(fused_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
        )

    def forward(
        self,
        f_rgb: torch.Tensor,
        f_freq: torch.Tensor,
        f_tex: torch.Tensor,
        q_vec: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        n_rgb = self.rgb_norm(f_rgb)
        n_freq = self.freq_norm(f_freq)
        n_tex = self.tex_norm(f_tex)

        gates = None
        if q_vec is not None:
            gates = self.gate_mlp(q_vec)  # [B, 3]
            n_rgb = n_rgb * (0.5 + gates[:, 0:1])
            n_freq = n_freq * (0.5 + gates[:, 1:2])
            n_tex = n_tex * (0.5 + gates[:, 2:3])

        fused = self.proj(torch.cat([n_rgb, n_freq, n_tex], dim=1))
        return fused, gates
