#!/usr/bin/env python3
"""Separately Versioned Candidate Experiment: Domain-Augmented Combined SVM (v4-candidate).

Trains ONLY on the 591-sample MONOT/ONOT train split with controlled domain-shift
augmentations (JPEG Q60, 150x200 + Q60, Gaussian blur k=5) to test whether
multi-domain training reduces genuine false positives on degraded/casual images
without sacrificing standardized-portrait morph sensitivity.

Preserves all 21 canonical checkpoints and model_registry.json untouched.
Saves candidate artifact to models/candidates/combined_svm_domain_aug_v4.joblib
and public-safe comparison metrics to reports/candidate_domain_evaluation.json.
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
from PIL import Image
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))

from morphguard.feature_extraction import extract_features
from morphguard.preprocessing import FacePreprocessor


def wilson_ci(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z**2 / n
    center = (p + z**2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z**2 / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def apply_transform(rgb: np.ndarray, kind: str) -> bytes:
    pil = Image.fromarray(rgb)
    buf = io.BytesIO()
    if kind == "original":
        pil.save(buf, format="JPEG", quality=95)
    elif kind == "jpeg_q60":
        pil.save(buf, format="JPEG", quality=60)
    elif kind == "resize_150x200_q60":
        pil.resize((150, 200), Image.Resampling.BILINEAR).save(buf, format="JPEG", quality=60)
    elif kind == "gaussian_blur_k5":
        b = cv2.GaussianBlur(rgb, (5, 5), 0)
        Image.fromarray(b).save(buf, format="JPEG", quality=90)
    elif kind == "gaussian_blur_k9":
        b = cv2.GaussianBlur(rgb, (9, 9), 0)
        Image.fromarray(b).save(buf, format="JPEG", quality=90)
    else:
        raise ValueError(kind)
    return buf.getvalue()


def extract_from_bytes(preproc: FacePreprocessor, payload: bytes) -> np.ndarray | None:
    img = preproc.load(io.BytesIO(payload))
    faces = preproc.detect(img)
    if not faces:
        return None
    crop = preproc.transform(img, faces[0])
    feats = extract_features(crop)
    return feats["combined"].astype(np.float32)


def compute_metrics(y_true: np.ndarray, scores: np.ndarray, thresh: float) -> dict:
    y_pred = (scores >= thresh).astype(int)
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    apcer = fn / (tp + fn) if (tp + fn) else 0.0
    bpcer = fp / (tn + fp) if (tn + fp) else 0.0
    acer = (apcer + bpcer) / 2.0
    acc = (tp + tn) / len(y_true) if len(y_true) else 0.0
    return {
        "threshold": round(float(thresh), 6),
        "accuracy": round(acc, 4),
        "apcer": round(apcer, 4),
        "apcer_ci95": wilson_ci(fn, tp + fn),
        "bpcer": round(bpcer, 4),
        "bpcer_ci95": wilson_ci(fp, tn + fp),
        "acer": round(acer, 4),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


def main() -> None:
    df = pd.read_csv(ROOT / "data/manifests/reviewed_label_manifest.csv")
    df = df[df["reviewer_status"] == "approved"].copy()
    preproc = FacePreprocessor()

    # 1. Build augmented training set from train split ONLY (591 images)
    train_df = df[df["split"] == "train"]
    X_tr, y_tr = [], []
    train_augs = ["original", "jpeg_q60", "resize_150x200_q60", "gaussian_blur_k5"]
    for _, row in train_df.iterrows():
        rgb = preproc.load(ROOT / str(row["image_path"]))
        lbl = 1 if row["verified_label"] == "morphed" else 0
        for aug in train_augs:
            vec = extract_from_bytes(preproc, apply_transform(rgb, aug))
            if vec is not None and np.isfinite(vec).all():
                X_tr.append(vec)
                y_tr.append(lbl)

    X_tr_arr = np.asarray(X_tr, dtype=np.float32)
    y_tr_arr = np.asarray(y_tr, dtype=np.int64)
    print(f"Candidate training samples (with 4x domain aug): {len(X_tr_arr)} (genuine={int(np.sum(y_tr_arr==0))}, morphed={int(np.sum(y_tr_arr==1))})")

    t0 = time.perf_counter()
    cand_pipe = Pipeline([
        ("standardscaler", StandardScaler()),
        ("svc", SVC(kernel="rbf", C=1.0, probability=True, class_weight="balanced", random_state=42)),
    ])
    cand_pipe.fit(X_tr_arr, y_tr_arr)
    train_sec = time.perf_counter() - t0
    print(f"Trained candidate SVM in {train_sec:.2f}s")

    # 2. Calibrate threshold on validation split (original + resize_150x200_q60 + blur_k5)
    val_df = df[df["split"] == "validation"]
    X_val, y_val = [], []
    for _, row in val_df.iterrows():
        rgb = preproc.load(ROOT / str(row["image_path"]))
        lbl = 1 if row["verified_label"] == "morphed" else 0
        for aug in ["original", "resize_150x200_q60", "gaussian_blur_k5"]:
            vec = extract_from_bytes(preproc, apply_transform(rgb, aug))
            if vec is not None and np.isfinite(vec).all():
                X_val.append(vec)
                y_val.append(lbl)
    X_val_arr = np.asarray(X_val, dtype=np.float32)
    y_val_arr = np.asarray(y_val, dtype=np.int64)
    val_scores = cand_pipe.predict_proba(X_val_arr)[:, 1]

    candidates = np.percentile(val_scores, np.linspace(1, 99, 199))
    best_thresh, best_acer = 0.5, 1.0
    for th in candidates:
        m = compute_metrics(y_val_arr, val_scores, float(th))
        if m["acer"] < best_acer:
            best_acer = m["acer"]
            best_thresh = float(th)
    print(f"Candidate validation min-ACER threshold: tau*={best_thresh:.4f} (Val ACER={best_acer:.4f}, Val AUC={roc_auc_score(y_val_arr, val_scores):.4f})")

    # Save candidate model separately
    cand_dir = ROOT / "models/candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)
    cand_path = cand_dir / "combined_svm_domain_aug_v4.joblib"
    joblib.dump(cand_pipe, cand_path)

    # 3. Evaluate on untouched 285-sample held-out test set across domains
    test_df = df[df["split"] == "test"]
    loaded_test = [(preproc.load(ROOT / str(r["image_path"])), 1 if r["verified_label"] == "morphed" else 0) for _, r in test_df.iterrows()]

    test_domains = ["original", "jpeg_q60", "resize_150x200_q60", "gaussian_blur_k9"]
    results = {}
    for dom in test_domains:
        yt, ys = [], []
        runtimes = []
        for rgb, lbl in loaded_test:
            payload = apply_transform(rgb, dom)
            ts = time.perf_counter()
            vec = extract_from_bytes(preproc, payload)
            if vec is not None and np.isfinite(vec).all():
                sc = float(cand_pipe.predict_proba(vec.reshape(1, -1))[0, 1])
                yt.append(lbl)
                ys.append(sc)
            runtimes.append((time.perf_counter() - ts) * 1000.0)
        yt_arr = np.asarray(yt, dtype=np.int64)
        ys_arr = np.asarray(ys, dtype=np.float64)
        m = compute_metrics(yt_arr, ys_arr, best_thresh)
        m["roc_auc_detected"] = round(float(roc_auc_score(yt_arr, ys_arr)), 4)
        m["n_detected"] = len(yt_arr)
        m["mean_runtime_ms"] = round(float(np.mean(runtimes)), 2)
        results[dom] = m
        print(
            f"  [Candidate {dom:<20}] det={len(yt_arr)}/285 | BPCER={m['bpcer']:.2%} {m['bpcer_ci95']} | "
            f"APCER={m['apcer']:.2%} {m['apcer_ci95']} | ACER={m['acer']:.4f} | AUC={m['roc_auc_detected']:.4f}"
        )

    out = {
        "candidate_name": "combined_svm_domain_aug_v4",
        "artifact_path": str(cand_path.relative_to(ROOT)).replace("\\", "/"),
        "train_samples": int(len(X_tr_arr)),
        "train_seconds": round(train_sec, 2),
        "calibrated_threshold": round(best_thresh, 6),
        "validation_acer": round(best_acer, 4),
        "validation_auc": round(float(roc_auc_score(y_val_arr, val_scores)), 4),
        "test_domain_results": results,
    }
    out_path = ROOT / "reports/candidate_domain_evaluation.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved candidate report to {out_path}")


if __name__ == "__main__":
    main()
