#!/usr/bin/env python3
"""Train a dedicated AI Face-Swap Detector (AFFNet faceswap head) on
authorized OpenRL/DeepFakeFace (InsightFace) vs Genuine (FFHQ + LFW + MONOT/ONOT).

Keeps morph and face-swap tasks completely separate. Evaluates on the untouched
held-out test split and saves checkpoint to
models/candidates/affnet_faceswap_v4.pt + reports/faceswap_evaluation.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from morphguard.models import AFFNet, AFFNetConfig
from morphguard.preprocessing.quality_assessment import compute_quality_vector
from scripts.train_affnet import set_seed, smartphone_augment, find_best_threshold


class FaceSwapDataset(Dataset):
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
        y = 1 if r["label"] == "faceswap" else 0
        return tensor, torch.from_numpy(q_vec).float(), torch.tensor(y, dtype=torch.long)


@torch.no_grad()
def predict_fs(model: AFFNet, loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    ys, ps = [], []
    for x, q, y in loader:
        out = model(x, q)
        probs = torch.softmax(out["faceswap_logits"], dim=1)[:, 1]
        ys.append(y.numpy())
        ps.append(probs.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def main() -> None:
    set_seed(42)
    df = pd.read_csv(ROOT / "data/external/crops_manifest.csv")
    fs_df = df[df["label"].isin(["genuine", "faceswap"])].copy()
    train_df = fs_df[fs_df["split"] == "train"].copy()
    val_df = fs_df[fs_df["split"] == "validation"].copy()
    test_df = fs_df[fs_df["split"] == "test"].copy()

    print(f"FaceSwap Train: {len(train_df)} (faceswap={int((train_df['label']=='faceswap').sum())}, genuine={int((train_df['label']=='genuine').sum())})")
    print(f"FaceSwap Val:   {len(val_df)}")
    print(f"FaceSwap Test:  {len(test_df)}")

    train_ds = FaceSwapDataset(train_df, augment=True)
    val_ds = FaceSwapDataset(val_df, augment=False)
    test_ds = FaceSwapDataset(test_df, augment=False)

    labels = (train_df["label"] == "faceswap").astype(int).values
    cc = np.bincount(labels)
    weights = np.array([1.0 / cc[y] for y in labels], dtype=np.float64)
    sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=32, sampler=sampler, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)

    cfg = AFFNetConfig(backbone="mobilenet_v3_small", pretrained_backbone=True, mode="full", use_quality_gating=True)
    model = AFFNet(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    epochs = 6
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_acer, best_th, best_state = 1.0, 0.5, None
    history = []
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        tot_loss, nb = 0.0, 0
        for x, q, y in train_loader:
            optimizer.zero_grad()
            out = model(x, q)
            loss = criterion(out["faceswap_logits"], y)
            loss.backward()
            optimizer.step()
            tot_loss += float(loss.item())
            nb += 1
        scheduler.step()

        yv, pv = predict_fs(model, val_loader)
        v_auc = float(roc_auc_score(yv, pv))
        th, acer, apcer, bpcer = find_best_threshold(yv, pv)
        history.append({
            "epoch": ep,
            "train_loss": round(tot_loss / max(1, nb), 4),
            "val_auc": round(v_auc, 4),
            "val_acer": round(acer, 4),
            "val_fnr": round(apcer, 4),
            "val_fpr": round(bpcer, 4),
            "val_threshold": round(th, 4),
        })
        print(f"  [FaceSwap] Ep {ep}/{epochs} | loss={history[-1]['train_loss']:.4f} | val_AUC={v_auc:.4f} | val_ACER={acer:.4f} (FNR={apcer:.2%}, FPR={bpcer:.2%})")
        if acer < best_acer:
            best_acer, best_th = acer, th
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    train_sec = round(time.perf_counter() - t0, 2)
    if best_state is not None:
        model.load_state_dict(best_state)

    ckpt_path = ROOT / "models/candidates/affnet_faceswap_v4.pt"
    model.save_checkpoint(ckpt_path, extra={"calibrated_threshold": best_th, "task": "faceswap"})

    # Independent Test Evaluation
    yt, pt = predict_fs(model, test_loader)
    yp = (pt >= best_th).astype(int)
    tp = int(np.sum((yp == 1) & (yt == 1)))
    tn = int(np.sum((yp == 0) & (yt == 0)))
    fp = int(np.sum((yp == 1) & (yt == 0)))
    fn = int(np.sum((yp == 0) & (yt == 1)))
    test_fnr = fn / (tp + fn) if (tp + fn) else 0.0
    test_fpr = fp / (tn + fp) if (tn + fp) else 0.0
    test_acer = 0.5 * (test_fnr + test_fpr)
    test_acc = (tp + tn) / len(yt)
    test_auc = float(roc_auc_score(yt, pt))

    print(f"\n[FaceSwap Held-Out Test] n={len(yt)} | Acc={test_acc:.2%} | FPR={test_fpr:.2%} | FNR={test_fnr:.2%} | ACER={test_acer:.4f} | AUC={test_auc:.4f}")
    report = {
        "model": "affnet_faceswap_v4",
        "checkpoint": str(ckpt_path.relative_to(ROOT)).replace("\\", "/"),
        "train_seconds": train_sec,
        "calibrated_threshold": round(best_th, 6),
        "test_metrics": {
            "n": int(len(yt)),
            "accuracy": round(test_acc, 4),
            "fpr": round(test_fpr, 4),
            "fnr": round(test_fnr, 4),
            "acer": round(test_acer, 4),
            "roc_auc": round(test_auc, 4),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        },
        "history": history,
    }
    out_path = ROOT / "reports/faceswap_evaluation.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved FaceSwap report to {out_path}")


if __name__ == "__main__":
    main()
