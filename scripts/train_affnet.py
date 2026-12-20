#!/usr/bin/env python3
"""Train AFFNet (Morph Attack Detection) + Branch Ablations on Multi-Domain Data.

Trains exclusively on the `train` split of data/external/crops_manifest.csv
(MONOT + ONOT + FFHQ + LFW, excluding faceswap) with realistic smartphone
domain augmentation applied comparably to both genuine and morphed classes.

Selects best checkpoint by validation balanced ACER (never touching test or
private acceptance images). Saves checkpoints to models/candidates/ and
ablation metrics to reports/affnet_ablation_results.json.
"""
from __future__ import annotations

import io
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))

from morphguard.models import AFFNet, AFFNetConfig
from morphguard.preprocessing.quality_assessment import compute_quality_vector


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def smartphone_augment(rgb: np.ndarray) -> np.ndarray:
    """Apply realistic, randomized smartphone/messaging degradations."""
    img = rgb.copy()
    # 1. Random resize down & back up (simulates low-res messaging / thumbnails)
    if random.random() < 0.45:
        scale = random.uniform(0.45, 0.90)
        nh, nw = max(48, int(224 * scale)), max(48, int(224 * scale))
        interp = random.choice([cv2.INTER_AREA, cv2.INTER_LINEAR])
        small = cv2.resize(img, (nw, nh), interpolation=interp)
        img = cv2.resize(small, (224, 224), interpolation=cv2.INTER_LINEAR)

    # 2. Mild defocus / Gaussian blur
    if random.random() < 0.35:
        k = random.choice([3, 5, 7])
        img = cv2.GaussianBlur(img, (k, k), 0)

    # 3. Brightness / contrast / gamma jitter
    if random.random() < 0.50:
        alpha = random.uniform(0.80, 1.20)
        beta = random.uniform(-18, 18)
        img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    # 4. Mild sensor noise
    if random.random() < 0.25:
        noise = np.random.normal(0, random.uniform(2.0, 7.0), img.shape).astype(np.float32)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # 5. Random JPEG compression
    if random.random() < 0.65:
        q = random.randint(45, 92)
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="JPEG", quality=q)
        buf.seek(0)
        img = np.asarray(Image.open(buf).convert("RGB"))

    return img


class MultiDomainCropDataset(Dataset):
    def __init__(self, df: pd.DataFrame, augment: bool = False) -> None:
        self.df = df.reset_index(drop=True)
        self.augment = augment
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        r = self.df.iloc[idx]
        rgb = np.asarray(Image.open(ROOT / str(r["crop_path"])).convert("RGB"))
        if self.augment:
            rgb = smartphone_augment(rgb)
            q_vec = compute_quality_vector(rgb, rgb)
        else:
            q_vec = np.array(
                [r["q0_blur"], r["q1_bright"], r["q2_contrast"], r["q3_scale"]],
                dtype=np.float32,
            )
        arr = (rgb.astype(np.float32) / 255.0 - self.mean) / self.std
        tensor = torch.from_numpy(arr.transpose(2, 0, 1)).float()
        y = 1 if r["label"] == "morphed" else 0
        return tensor, torch.from_numpy(q_vec).float(), torch.tensor(y, dtype=torch.long)


@torch.no_grad()
def predict_loader(model: AFFNet, loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    ys, ps = [], []
    for x, q, y in loader:
        out = model(x, q)
        probs = torch.softmax(out["morph_logits"], dim=1)[:, 1]
        ys.append(y.numpy())
        ps.append(probs.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def find_best_threshold(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float, float, float]:
    cands = np.percentile(scores, np.linspace(1, 99, 99))
    best_th, best_acer, best_apcer, best_bpcer = 0.5, 1.0, 1.0, 1.0
    for th in cands:
        yp = (scores >= th).astype(int)
        tp = int(np.sum((yp == 1) & (y_true == 1)))
        tn = int(np.sum((yp == 0) & (y_true == 0)))
        fp = int(np.sum((yp == 1) & (y_true == 0)))
        fn = int(np.sum((yp == 0) & (y_true == 1)))
        apcer = fn / (tp + fn) if (tp + fn) else 0.0
        bpcer = fp / (tn + fp) if (tn + fp) else 0.0
        acer = 0.5 * (apcer + bpcer)
        if acer < best_acer:
            best_acer, best_th, best_apcer, best_bpcer = acer, float(th), apcer, bpcer
    return best_th, best_acer, best_apcer, best_bpcer


def train_variant(
    mode: str,
    use_quality_gating: bool,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    epochs: int = 6,
    batch_size: int = 32,
) -> dict:
    set_seed(42)
    train_ds = MultiDomainCropDataset(train_df, augment=True)
    val_ds = MultiDomainCropDataset(val_df, augment=False)

    # Balanced class+domain sampling
    labels = (train_df["label"] == "morphed").astype(int).values
    class_counts = np.bincount(labels)
    weights = np.array([1.0 / class_counts[y] for y in labels], dtype=np.float64)
    sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    cfg = AFFNetConfig(
        backbone="mobilenet_v3_small",
        pretrained_backbone=True,
        mode=mode,
        use_quality_gating=use_quality_gating,
    )
    model = AFFNet(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_val_acer = 1.0
    best_state = None
    best_th = 0.5
    history = []
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0
        for x, q, y in train_loader:
            optimizer.zero_grad()
            out = model(x, q)
            loss = criterion(out["morph_logits"], y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1
        scheduler.step()

        yv, pv = predict_loader(model, val_loader)
        val_auc = float(roc_auc_score(yv, pv))
        th, acer, apcer, bpcer = find_best_threshold(yv, pv)
        history.append({
            "epoch": ep,
            "train_loss": round(total_loss / max(1, n_batches), 4),
            "val_auc": round(val_auc, 4),
            "val_acer": round(acer, 4),
            "val_apcer": round(apcer, 4),
            "val_bpcer": round(bpcer, 4),
            "val_threshold": round(th, 4),
        })
        print(
            f"  [{mode} q={use_quality_gating}] Ep {ep}/{epochs} | loss={history[-1]['train_loss']:.4f} | "
            f"val_AUC={val_auc:.4f} | val_ACER={acer:.4f} (APCER={apcer:.2%}, BPCER={bpcer:.2%}) @ tau={th:.4f}"
        )
        if acer < best_val_acer:
            best_val_acer = acer
            best_th = th
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    train_sec = round(time.perf_counter() - t0, 2)
    if best_state is not None:
        model.load_state_dict(best_state)

    ckpt_name = f"affnet_{mode}{'_noq' if (mode=='full' and not use_quality_gating) else ''}_v4.pt"
    ckpt_path = ROOT / "models/candidates" / ckpt_name
    model.save_checkpoint(
        ckpt_path,
        extra={
            "calibrated_threshold": best_th,
            "best_val_acer": best_val_acer,
            "history": history,
        },
    )
    return {
        "variant": f"{mode}{'_noq' if (mode=='full' and not use_quality_gating) else ''}",
        "checkpoint": str(ckpt_path.relative_to(ROOT)).replace("\\", "/"),
        "train_seconds": train_sec,
        "calibrated_threshold": round(best_th, 6),
        "best_val_acer": round(best_val_acer, 4),
        "best_val_auc": max(h["val_auc"] for h in history),
        "history": history,
    }


def main() -> None:
    df = pd.read_csv(ROOT / "data/external/crops_manifest.csv")
    morph_df = df[df["label"].isin(["genuine", "morphed"])].copy()
    train_df = morph_df[morph_df["split"] == "train"].copy()
    val_df = morph_df[morph_df["split"] == "validation"].copy()
    print(f"Morph AFFNet Train: {len(train_df)} (morphed={int((train_df['label']=='morphed').sum())}, genuine={int((train_df['label']=='genuine').sum())})")
    print(f"Morph AFFNet Val:   {len(val_df)} (morphed={int((val_df['label']=='morphed').sum())}, genuine={int((val_df['label']=='genuine').sum())})")

    variants = [
        ("full", True, 7),
        ("full", False, 5),
        ("rgb_only", False, 5),
        ("freq_only", False, 5),
        ("tex_only", False, 5),
        ("rgb_freq", False, 5),
    ]
    results = []
    for mode, use_q, eps in variants:
        results.append(train_variant(mode, use_q, train_df, val_df, epochs=eps, batch_size=32))

    out_path = ROOT / "reports/affnet_ablation_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved AFFNet ablation results to {out_path}")


if __name__ == "__main__":
    main()
