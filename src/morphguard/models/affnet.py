"""AFFNet — Adaptive Face Forensics Network (Experimental V4 Architecture).

Combines:
  1. RGB Appearance Branch (MobileNetV3-Small or EfficientNet-B0 backbone)
  2. Frequency-Domain Branch (FFT log-magnitude + high-pass residual)
  3. Multi-Scale Texture Branch (instance-normalized SRM/gradient residuals)
  4. Quality-Conditioned Fusion (soft gating conditioned on blur/brightness/contrast/scale)
  5. Dual Forensic Heads:
     - morph_head: Binary Facial Morph Attack Detection (genuine vs morphed)
     - faceswap_head: Binary AI Face-Swap Detection (genuine vs faceswap)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn
from torchvision import models

from .frequency_branch import FrequencyBranch
from .quality_fusion import QualityConditionedFusion
from .texture_branch import TextureBranch


@dataclass
class AFFNetConfig:
    backbone: Literal["mobilenet_v3_small", "resnet18"] = "mobilenet_v3_small"
    pretrained_backbone: bool = True
    mode: Literal["full", "rgb_only", "freq_only", "tex_only", "rgb_freq", "rgb_tex"] = "full"
    use_quality_gating: bool = True
    rgb_dim: int = 256
    freq_dim: int = 128
    tex_dim: int = 128
    fused_dim: int = 256
    quality_dim: int = 4


class AFFNet(nn.Module):
    """Adaptive Face Forensics Network with configurable ablation modes."""

    def __init__(self, config: AFFNetConfig | None = None) -> None:
        super().__init__()
        self.config = config or AFFNetConfig()
        cfg = self.config

        # 1. RGB backbone
        if cfg.backbone == "mobilenet_v3_small":
            weights = models.MobileNet_V3_Small_Weights.DEFAULT if cfg.pretrained_backbone else None
            net = models.mobilenet_v3_small(weights=weights)
            in_feat = net.classifier[0].in_features
            net.classifier = nn.Identity()
            self.rgb_backbone = net
        elif cfg.backbone == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if cfg.pretrained_backbone else None
            net = models.resnet18(weights=weights)
            in_feat = net.fc.in_features
            net.fc = nn.Identity()
            self.rgb_backbone = net
        else:
            raise ValueError(f"Unsupported backbone: {cfg.backbone}")

        self.rgb_proj = nn.Sequential(
            nn.Linear(in_feat, cfg.rgb_dim),
            nn.LayerNorm(cfg.rgb_dim),
            nn.ReLU(inplace=True),
        )
        self.freq_branch = FrequencyBranch(out_dim=cfg.freq_dim)
        self.tex_branch = TextureBranch(out_dim=cfg.tex_dim)
        self.fusion = QualityConditionedFusion(
            rgb_dim=cfg.rgb_dim,
            freq_dim=cfg.freq_dim,
            tex_dim=cfg.tex_dim,
            quality_dim=cfg.quality_dim,
            fused_dim=cfg.fused_dim,
        )

        self.morph_head = nn.Linear(cfg.fused_dim, 2)
        self.faceswap_head = nn.Linear(cfg.fused_dim, 2)

    def forward(
        self,
        x_rgb: torch.Tensor,
        q_vec: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        cfg = self.config
        B = x_rgb.size(0)
        device = x_rgb.device

        use_rgb = cfg.mode in {"full", "rgb_only", "rgb_freq", "rgb_tex"}
        use_freq = cfg.mode in {"full", "freq_only", "rgb_freq"}
        use_tex = cfg.mode in {"full", "tex_only", "rgb_tex"}

        f_rgb = self.rgb_proj(self.rgb_backbone(x_rgb)) if use_rgb else torch.zeros(B, cfg.rgb_dim, device=device)
        f_freq = self.freq_branch(x_rgb) if use_freq else torch.zeros(B, cfg.freq_dim, device=device)
        f_tex = self.tex_branch(x_rgb) if use_tex else torch.zeros(B, cfg.tex_dim, device=device)

        q_in = q_vec if (cfg.use_quality_gating and q_vec is not None) else None
        fused, gates = self.fusion(f_rgb, f_freq, f_tex, q_in)

        out = {
            "morph_logits": self.morph_head(fused),
            "faceswap_logits": self.faceswap_head(fused),
            "embedding": fused,
        }
        if gates is not None:
            out["quality_gates"] = gates
        return out

    def save_checkpoint(self, path: Path, extra: dict | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": asdict(self.config),
            "state_dict": self.state_dict(),
        }
        if extra:
            payload.update(extra)
        torch.save(payload, path)

    @classmethod
    def load_checkpoint(cls, path: Path, map_location: str = "cpu") -> tuple["AFFNet", dict]:
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
        cfg = AFFNetConfig(**ckpt["config"])
        model = cls(cfg)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return model, ckpt
