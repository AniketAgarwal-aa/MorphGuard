#!/usr/bin/env python3
"""Independent Cross-Domain Evaluation of V4 AFFNet & Historical Baselines.

Evaluates on:
  1. MONOT standardized test split (genuine + morphed)
  2. MONOT degraded test split (150x200 + JPEG Q60, Gaussian Blur k=9)
  3. Fresh Untouched External Casual Genuine Test (FFHQ + LFW test splits)

Computes BPCER, APCER, ACER, ROC-AUC, 95% Wilson CIs, and CPU latency.
Saves results to reports/cross_domain_evaluation.json.
"""
from __future__ import annotations

import io
import json
import math
import sys
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))

from morphguard.feature_extraction import extract_features
from morphguard.models import AFFNet
from morphguard.preprocessing.quality_assessment import compute_quality_vector


def wilson_ci(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z**2 / n
    center = (p + z**2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z**2 / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def eval_metrics(y_true: np.ndarray, scores: np.ndarray, thresh: float) -> dict:
    yp = (scores >= thresh).astype(int)
    tp = int(np.sum((yp == 1) & (y_true == 1)))
    tn = int(np.sum((yp == 0) & (y_true == 0)))
    fp = int(np.sum((yp == 1) & (y_true == 0)))
    fn = int(np.sum((yp == 0) & (y_true == 1)))
    n_pos = tp + fn
    n_neg = tn + fp
    apcer = fn / n_pos if n_pos else None
    bpcer = fp / n_neg if n_neg else None
    acer = 0.5 * (apcer + bpcer) if (apcer is not None and bpcer is not None) else None
    auc_v = float(roc_auc_score(y_true, scores)) if len(np.unique(y_true)) == 2 else None
    return {
        "n": int(len(y_true)),
        "apcer": round(apcer, 4) if apcer is not None else None,
        "apcer_ci95": wilson_ci(fn, n_pos) if n_pos else None,
        "bpcer": round(bpcer, 4) if bpcer is not None else None,
        "bpcer_ci95": wilson_ci(fp, n_neg) if n_neg else None,
        "acer": round(acer, 4) if acer is not None else None,
        "roc_auc": round(auc_v, 4) if auc_v is not None else None,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


def degrade_crop(rgb: np.ndarray, kind: str) -> np.ndarray:
    if kind == "original":
        return rgb
    elif kind == "resize_150x200_q60":
        small = cv2.resize(rgb, (150, 200), interpolation=cv2.INTER_LINEAR)
        buf = io.BytesIO()
        Image.fromarray(small).save(buf, format="JPEG", quality=60)
        buf.seek(0)
        up = np.asarray(Image.open(buf).convert("RGB"))
        return cv2.resize(up, (224, 224), interpolation=cv2.INTER_LINEAR)
    elif kind == "gaussian_blur_k9":
        return cv2.GaussianBlur(rgb, (9, 9), 0)
    raise ValueError(kind)


@torch.no_grad()
def score_affnet(model: AFFNet, crops: list[np.ndarray]) -> tuple[np.ndarray, float]:
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
    scores = []
    t0 = time.perf_counter()
    for i in range(0, len(crops), 32):
        batch_c = crops[i:i+32]
        xs, qs = [], []
        for c in batch_c:
            arr = (c.astype(np.float32) / 255.0 - mean) / std
            xs.append(arr.transpose(2, 0, 1))
            qs.append(compute_quality_vector(c, c))
        xt = torch.from_numpy(np.asarray(xs, dtype=np.float32))
        qt = torch.from_numpy(np.asarray(qs, dtype=np.float32))
        out = model(xt, qt)
        probs = torch.softmax(out["morph_logits"], dim=1)[:, 1].numpy()
        scores.extend(probs.tolist())
    ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(crops))
    return np.asarray(scores, dtype=np.float64), round(ms, 2)


def score_svm(pipe, crops: list[np.ndarray]) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    feats = [extract_features(c)["combined"] for c in crops]
    X = np.asarray(feats, dtype=np.float32)
    probs = pipe.predict_proba(X)[:, 1]
    ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(crops))
    return probs.astype(np.float64), round(ms, 2)


def main() -> None:
    df = pd.read_csv(ROOT / "data/external/crops_manifest.csv")
    test_df = df[df["split"] == "test"].copy()

    monot_df = test_df[test_df["dataset"] == "MONOT"].copy()
    casual_df = test_df[test_df["dataset"].isin(["FFHQ", "LFW"])].copy()

    monot_crops = [np.asarray(Image.open(ROOT / str(p)).convert("RGB")) for p in monot_df["crop_path"]]
    monot_y = (monot_df["label"] == "morphed").astype(int).values
    monot_deg_resize = [degrade_crop(c, "resize_150x200_q60") for c in monot_crops]
    monot_deg_blur = [degrade_crop(c, "gaussian_blur_k9") for c in monot_crops]

    casual_crops = [np.asarray(Image.open(ROOT / str(p)).convert("RGB")) for p in casual_df["crop_path"]]
    casual_y = np.zeros(len(casual_crops), dtype=int)

    results = {}

    # 1. Baselines
    for name, path_str, th in [
        ("combined_svm_canonical", "models/trained/combined_svm.joblib", 0.0051),
        ("combined_svm_domain_aug_v4", "models/candidates/combined_svm_domain_aug_v4.joblib", 0.0027),
    ]:
        p = ROOT / path_str
        if not p.exists():
            continue
        pipe = joblib.load(p)
        s_std, ms_std = score_svm(pipe, monot_crops)
        s_res, _ = score_svm(pipe, monot_deg_resize)
        s_blr, _ = score_svm(pipe, monot_deg_blur)
        s_cas, ms_cas = score_svm(pipe, casual_crops)
        results[name] = {
            "threshold": th,
            "monot_standardized": eval_metrics(monot_y, s_std, th),
            "monot_resize_q60": eval_metrics(monot_y, s_res, th),
            "monot_blur_k9": eval_metrics(monot_y, s_blr, th),
            "casual_ffhq_lfw": eval_metrics(casual_y, s_cas, th),
            "cpu_ms_per_crop": ms_std,
        }
        print(f"[{name}] MONOT ACER={results[name]['monot_standardized']['acer']} | Casual BPCER={results[name]['casual_ffhq_lfw']['bpcer']:.2%}")

    # 2. AFFNet variants
    for ckpt in sorted((ROOT / "models/candidates").glob("affnet_*_v4.pt")):
        if "faceswap" in ckpt.name:
            continue
        model, meta = AFFNet.load_checkpoint(ckpt)
        th = float(meta.get("calibrated_threshold", 0.5))
        s_std, ms_std = score_affnet(model, monot_crops)
        s_res, _ = score_affnet(model, monot_deg_resize)
        s_blr, _ = score_affnet(model, monot_deg_blur)
        s_cas, _ = score_affnet(model, casual_crops)
        results[ckpt.stem] = {
            "threshold": round(th, 6),
            "monot_standardized": eval_metrics(monot_y, s_std, th),
            "monot_resize_q60": eval_metrics(monot_y, s_res, th),
            "monot_blur_k9": eval_metrics(monot_y, s_blr, th),
            "casual_ffhq_lfw": eval_metrics(casual_y, s_cas, th),
            "cpu_ms_per_crop": ms_std,
        }
        print(f"[{ckpt.stem}] MONOT ACER={results[ckpt.stem]['monot_standardized']['acer']} (AUC={results[ckpt.stem]['monot_standardized']['roc_auc']}) | Casual BPCER={results[ckpt.stem]['casual_ffhq_lfw']['bpcer']:.2%} | {ms_std}ms")

    out_path = ROOT / "reports/cross_domain_evaluation.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved cross-domain evaluation to {out_path}")


if __name__ == "__main__":
    main()
