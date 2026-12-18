#!/usr/bin/env python3
"""Scientific Diagnosis, Validation ROC/Threshold Analysis, and Domain-Labeled Evaluation Harness.

Generates:
  - reports/figures/combined_svm_val_roc_and_scores.png
  - reports/domain_reliability_benchmark.json

All outputs are strictly public-safe aggregate metrics on MONOT/ONOT splits (zero private images).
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
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))

from morphguard.feature_extraction import extract_features
from morphguard.inference.service import InferenceService, load_joblib_model
from morphguard.preprocessing import FacePreprocessor


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score confidence interval for a binomial proportion."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z**2 / n
    center = (p + z**2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z**2 / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def load_val_features(manifest_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Load validation split combined features and labels from local feature cache."""
    val_df = manifest_df[manifest_df["split"] == "validation"]
    path_to_lbl = {
        str(r["image_path"]).replace("\\", "/"): (1 if r["verified_label"] == "morphed" else 0)
        for _, r in val_df.iterrows()
    }
    shards = sorted((ROOT / "data/cache/image_features").glob("features_*.npz"))
    X_val, y_val = [], []
    for s in shards:
        with np.load(s) as z:
            paths = [str(p).replace("\\", "/") for p in z["paths"]]
            data = z["X"]
            for i, p in enumerate(paths):
                if p in path_to_lbl:
                    X_val.append(data[i].astype(np.float32))
                    y_val.append(path_to_lbl[p])
    return np.asarray(X_val, dtype=np.float32), np.asarray(y_val, dtype=np.int64)


def compute_metrics(y_true: np.ndarray, scores: np.ndarray, thresh: float) -> dict:
    y_pred = (scores >= thresh).astype(int)
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    n_pos = tp + fn
    n_neg = tn + fp
    apcer = fn / n_pos if n_pos else 0.0
    bpcer = fp / n_neg if n_neg else 0.0
    acer = (apcer + bpcer) / 2.0
    acc = (tp + tn) / len(y_true) if len(y_true) else 0.0
    return {
        "threshold": round(float(thresh), 6),
        "accuracy": round(acc, 4),
        "apcer": round(apcer, 4),
        "apcer_ci95": list(wilson_ci(fn, n_pos)),
        "bpcer": round(bpcer, 4),
        "bpcer_ci95": list(wilson_ci(fp, n_neg)),
        "acer": round(acer, 4),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


def apply_domain_transform(rgb: np.ndarray, domain: str) -> bytes:
    """Apply controlled domain degradation and return encoded JPEG bytes."""
    pil = Image.fromarray(rgb)
    if domain == "standardized_original":
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=95)
        return buf.getvalue()
    elif domain == "jpeg_q60":
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=60)
        return buf.getvalue()
    elif domain == "resize_150x200_q60":
        resized = pil.resize((150, 200), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        resized.save(buf, format="JPEG", quality=60)
        return buf.getvalue()
    elif domain == "gaussian_blur_k9":
        blurred = cv2.GaussianBlur(rgb, (9, 9), 0)
        buf = io.BytesIO()
        Image.fromarray(blurred).save(buf, format="JPEG", quality=90)
        return buf.getvalue()
    elif domain == "illumination_dim":
        dimmed = np.clip(rgb.astype(np.float32) * 0.65, 0, 255).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(dimmed).save(buf, format="JPEG", quality=90)
        return buf.getvalue()
    raise ValueError(f"Unknown domain: {domain}")


def main() -> None:
    manifest_path = ROOT / "data/manifests/reviewed_label_manifest.csv"
    df = pd.read_csv(manifest_path)
    df = df[df["reviewer_status"] == "approved"].copy()

    # 1. Inspect combined_svm internals & validation distribution
    pipe = joblib.load(ROOT / "models/trained/combined_svm.joblib")
    svc = pipe.named_steps["svc"]
    X_val, y_val = load_val_features(df)
    val_probs = pipe.predict_proba(X_val)
    val_scores = val_probs[:, 1]
    val_margins = pipe.decision_function(X_val)

    gen_scores = val_scores[y_val == 0]
    mor_scores = val_scores[y_val == 1]

    fpr, tpr, roc_thresh = roc_curve(y_val, val_scores)
    val_auc = float(roc_auc_score(y_val, val_scores))

    # Validation-derived operating points (never using private acceptance images)
    j_idx = int(np.argmax(tpr - fpr))
    eer_idx = int(np.argmin(np.abs(fpr - (1.0 - tpr))))
    bpcer_5_candidates = np.where(fpr <= 0.055)[0]
    bpcer_5_idx = int(bpcer_5_candidates[-1]) if len(bpcer_5_candidates) else 0
    bpcer_10_candidates = np.where(fpr <= 0.105)[0]
    bpcer_10_idx = int(bpcer_10_candidates[-1]) if len(bpcer_10_candidates) else 0

    operating_points = {
        "canonical_min_acer": compute_metrics(y_val, val_scores, 0.0051),
        "youden_j": compute_metrics(y_val, val_scores, float(roc_thresh[j_idx])),
        "eer": compute_metrics(y_val, val_scores, float(roc_thresh[eer_idx])),
        "target_bpcer_10pct": compute_metrics(y_val, val_scores, float(roc_thresh[bpcer_10_idx])),
        "target_bpcer_5pct": compute_metrics(y_val, val_scores, float(roc_thresh[bpcer_5_idx])),
        "default_0_50": compute_metrics(y_val, val_scores, 0.50),
    }

    # Plot Validation ROC + Score Distribution (if matplotlib is installed)
    fig_dir = ROOT / "reports/figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_path = fig_dir / "combined_svm_val_roc_and_scores.png"
    if HAS_MPL:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

        ax1.plot(fpr, tpr, color="#0ea5e9", lw=2, label=f"Combined SVM (Val AUC = {val_auc:.4f})")
        ax1.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
        ax1.scatter(
            [operating_points["canonical_min_acer"]["bpcer"]],
            [1.0 - operating_points["canonical_min_acer"]["apcer"]],
            color="#ef4444", s=60, zorder=5, label=f"Canonical τ*=0.0051 (BPCER={operating_points['canonical_min_acer']['bpcer']:.2%})"
        )
        ax1.set_xlabel("False Positive Rate (BPCER)")
        ax1.set_ylabel("True Positive Rate (1 - APCER)")
        ax1.set_title("Validation ROC Curve (n = 321)")
        ax1.legend(loc="lower right", fontsize=8.5)
        ax1.grid(alpha=0.25)

        bins = np.linspace(0, 0.10, 40)
        ax2.hist(np.clip(gen_scores, 0, 0.10), bins=bins, alpha=0.65, color="#10b981", density=True, label=f"Genuine (n={len(gen_scores)})")
        ax2.hist(np.clip(mor_scores, 0, 0.10), bins=bins, alpha=0.55, color="#ef4444", density=True, label=f"Morphed (n={len(mor_scores)})")
        ax2.axvline(0.0051, color="#111827", linestyle="--", lw=1.8, label="Canonical τ* = 0.0051")
        ax2.set_xlabel("Platt-Scaled P(morphed) [clipped at 0.10]")
        ax2.set_ylabel("Density")
        ax2.set_title("Validation Score Distribution Compression")
        ax2.legend(loc="upper right", fontsize=8.5)
        ax2.grid(alpha=0.25)

        plt.tight_layout()
        plt.savefig(fig_path, dpi=150)
        plt.close(fig)

    # 2. Domain-labeled evaluation harness on ALL 285 held-out test images
    test_df = df[df["split"] == "test"].copy()
    adapter = load_joblib_model(ROOT / "models/trained/combined_svm.joblib", feature_key="combined", threshold=0.0051)
    svc_inf = InferenceService(model=adapter, threshold=0.0051)
    preproc = FacePreprocessor()

    domains = [
        "standardized_original",
        "jpeg_q60",
        "resize_150x200_q60",
        "gaussian_blur_k9",
        "illumination_dim",
    ]
    domain_results = {}

    # Pre-load test images once
    loaded_test = []
    for _, row in test_df.iterrows():
        img_p = ROOT / str(row["image_path"])
        lbl = 1 if row["verified_label"] == "morphed" else 0
        rgb = preproc.load(img_p)
        loaded_test.append((rgb, lbl, row["dataset"]))

    for dom in domains:
        y_true_det, y_score_det = [], []
        total_gen, total_mor = 0, 0
        det_fail_gen, det_fail_mor = 0, 0
        runtimes = []
        blur_vals_gen, blur_vals_mor = [], []

        for rgb, lbl, _ in loaded_test:
            if lbl == 0:
                total_gen += 1
            else:
                total_mor += 1

            if dom == "standardized_original":
                # Evaluate directly via raw bytes (JPEG Q95) for uniform pipeline timing
                payload = apply_domain_transform(rgb, dom)
            else:
                payload = apply_domain_transform(rgb, dom)

            t0 = time.perf_counter()
            res = svc_inf.analyse(io.BytesIO(payload))
            runtimes.append((time.perf_counter() - t0) * 1000.0)

            state = res.get("state")
            if state in {"FACE NOT DETECTED", "INVALID IMAGE", "INFERENCE ERROR", "FEATURE EXTRACTION FAILED"}:
                if lbl == 0:
                    det_fail_gen += 1
                else:
                    det_fail_mor += 1
            else:
                y_true_det.append(lbl)
                y_score_det.append(float(res["morph_probability"]))
                q = res.get("quality", {})
                if lbl == 0:
                    blur_vals_gen.append(float(q.get("blur_variance", 0.0)))
                else:
                    blur_vals_mor.append(float(q.get("blur_variance", 0.0)))

        y_true_arr = np.asarray(y_true_det, dtype=np.int64)
        y_score_arr = np.asarray(y_score_det, dtype=np.float64)
        m = compute_metrics(y_true_arr, y_score_arr, 0.0051)
        auc_val = float(roc_auc_score(y_true_arr, y_score_arr)) if len(np.unique(y_true_arr)) == 2 else 0.0

        total_n = total_gen + total_mor
        total_det_fail = det_fail_gen + det_fail_mor
        domain_results[dom] = {
            "n_total": total_n,
            "n_detected": len(y_true_arr),
            "face_detection_failure_rate": round(total_det_fail / total_n, 4),
            "face_detection_failures": {"genuine": det_fail_gen, "morphed": det_fail_mor},
            "roc_auc_detected": round(auc_val, 4),
            "mean_runtime_ms": round(float(np.mean(runtimes)), 2),
            "median_blur_genuine": round(float(np.median(blur_vals_gen)), 2) if blur_vals_gen else None,
            "median_blur_morphed": round(float(np.median(blur_vals_mor)), 2) if blur_vals_mor else None,
            **m,
        }
        print(
            f"[{dom:<22}] det={len(y_true_arr)}/{total_n} (fail={domain_results[dom]['face_detection_failure_rate']:.1%}) | "
            f"BPCER={m['bpcer']:.2%} {m['bpcer_ci95']} | APCER={m['apcer']:.2%} {m['apcer_ci95']} | "
            f"ACER={m['acer']:.4f} | AUC={auc_val:.4f} | {domain_results[dom]['mean_runtime_ms']:.1f}ms"
        )

    out = {
        "model": "combined_svm",
        "classes_": [int(c) for c in svc.classes_],
        "platt_probA": float(svc.probA_[0]),
        "platt_probB": float(svc.probB_[0]),
        "validation_summary": {
            "n_total": int(len(y_val)),
            "n_genuine": int(len(gen_scores)),
            "n_morphed": int(len(mor_scores)),
            "roc_auc": round(val_auc, 4),
            "genuine_score_quantiles": {
                "min": round(float(np.min(gen_scores)), 6),
                "median": round(float(np.median(gen_scores)), 6),
                "p90": round(float(np.percentile(gen_scores, 90)), 6),
                "max": round(float(np.max(gen_scores)), 6),
            },
            "morphed_score_quantiles": {
                "min": round(float(np.min(mor_scores)), 6),
                "p10": round(float(np.percentile(mor_scores, 10)), 6),
                "median": round(float(np.median(mor_scores)), 6),
                "max": round(float(np.max(mor_scores)), 6),
            },
            "genuine_margin_median": round(float(np.median(val_margins[y_val == 0])), 4),
            "morphed_margin_median": round(float(np.median(val_margins[y_val == 1])), 4),
            "operating_points": operating_points,
        },
        "test_domain_harness": domain_results,
    }

    out_path = ROOT / "reports/domain_reliability_benchmark.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved figure to {fig_path}")
    print(f"Saved benchmark JSON to {out_path}")


if __name__ == "__main__":
    main()
