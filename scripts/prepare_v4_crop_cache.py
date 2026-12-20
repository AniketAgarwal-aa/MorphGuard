#!/usr/bin/env python3
"""Pre-extract 224x224 lossless PNG face crops and 4-dim quality vectors
for all images in data/external/multidomain_manifest.csv using
AdaptiveFacePreprocessor.

Saves crops to data/external/crops/<idx>.png and writes
data/external/crops_manifest.csv (Git-ignored).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))

from morphguard.preprocessing.adaptive_pipeline import AdaptiveFacePreprocessor


def main() -> None:
    mdf = pd.read_csv(ROOT / "data/external/multidomain_manifest.csv")
    crops_dir = ROOT / "data/external/crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    preproc = AdaptiveFacePreprocessor()

    rows = []
    failed = 0
    for idx, r in mdf.iterrows():
        img_path = ROOT / str(r["image_path"])
        crop_path = crops_dir / f"crop_{idx:05d}.png"
        try:
            res = preproc.preprocess_v4(img_path)
        except Exception:
            res = None
        if res is None:
            failed += 1
            continue
        crop_rgb, q_vec, _ = res
        if not crop_path.exists():
            Image.fromarray(crop_rgb).save(crop_path, format="PNG")
        rows.append({
            "crop_path": str(crop_path.relative_to(ROOT)).replace("\\", "/"),
            "dataset": r["dataset"],
            "domain": r["domain"],
            "label": r["label"],
            "subject_id": r["subject_id"],
            "split": r["split"],
            "q0_blur": float(q_vec[0]),
            "q1_bright": float(q_vec[1]),
            "q2_contrast": float(q_vec[2]),
            "q3_scale": float(q_vec[3]),
        })
        if (idx + 1) % 500 == 0:
            print(f"  Processed {idx + 1}/{len(mdf)} (detected={len(rows)}, failed={failed})")

    out_df = pd.DataFrame(rows)
    out_csv = ROOT / "data/external/crops_manifest.csv"
    out_df.to_csv(out_csv, index=False)
    print(f"\nDone: {len(out_df)}/{len(mdf)} crops extracted ({failed} failed) -> {out_csv}")
    print(out_df.groupby(["dataset", "label", "split"]).size())


if __name__ == "__main__":
    main()
