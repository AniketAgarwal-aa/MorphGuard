#!/usr/bin/env python3
"""Build a unified, subject-disjoint multi-domain manifest for MorphGuard V4.

Preserves the exact canonical MONOT/ONOT train/validation/test splits untouched.
Assigns subject-disjoint 70/15/15 train/val/test splits for LFW, FFHQ, and
DeepFakeFace/InsightFace.

Outputs:
  - data/external/multidomain_manifest.csv (Git-ignored)
  - reports/multidomain_dataset_stats.json (public-safe aggregate stats)
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parents[1]


def assign_subject_split(subject_id: str, seed_salt: str = "morphguard_v4") -> str:
    h = int(hashlib.sha256(f"{seed_salt}:{subject_id}".encode("utf-8")).hexdigest()[:8], 16) % 100
    if h < 70:
        return "train"
    elif h < 85:
        return "validation"
    return "test"


def main() -> None:
    rows = []

    # 1. Canonical MONOT / ONOT (preserved untouched)
    rev_path = ROOT / "data/manifests/reviewed_label_manifest.csv"
    rev = pd.read_csv(rev_path)
    rev = rev[rev["reviewer_status"] == "approved"].copy()
    for _, r in rev.iterrows():
        rows.append({
            "image_path": str(r["image_path"]).replace("\\", "/"),
            "dataset": str(r["dataset"]),
            "domain": "standardized_passport",
            "label": str(r["verified_label"]),
            "subject_id": str(r["subject_id"]),
            "split": str(r["split"]),
        })

    # 2. External datasets
    for ext_csv in [
        ROOT / "data/external/lfw/manifest.csv",
        ROOT / "data/external/ffhq/manifest.csv",
        ROOT / "data/external/deepfakeface_insight/manifest.csv",
    ]:
        if not ext_csv.exists():
            print(f"[WARN] Missing external manifest: {ext_csv}")
            continue
        edf = pd.read_csv(ext_csv)
        for _, r in edf.iterrows():
            subj = str(r["subject_id"])
            rows.append({
                "image_path": str(r["image_path"]).replace("\\", "/"),
                "dataset": str(r["dataset"]),
                "domain": str(r["domain"]),
                "label": str(r["label"]),
                "subject_id": subj,
                "split": assign_subject_split(subj),
            })

    mdf = pd.DataFrame(rows)
    out_csv = ROOT / "data/external/multidomain_manifest.csv"
    mdf.to_csv(out_csv, index=False)

    # Verify zero subject overlap across splits
    split_subjs = {
        sp: set(mdf[mdf["split"] == sp]["subject_id"].astype(str))
        for sp in ["train", "validation", "test"]
    }
    overlaps = {
        "train_val": len(split_subjs["train"] & split_subjs["validation"]),
        "train_test": len(split_subjs["train"] & split_subjs["test"]),
        "val_test": len(split_subjs["validation"] & split_subjs["test"]),
    }

    counts = (
        mdf.groupby(["dataset", "domain", "label", "split"])
        .size()
        .reset_index(name="count")
        .to_dict(orient="records")
    )
    stats = {
        "total_records": int(len(mdf)),
        "subject_overlaps": overlaps,
        "breakdown": counts,
    }
    stats_path = ROOT / "reports/multidomain_dataset_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Total multi-domain records: {len(mdf)} | Subject overlaps: {overlaps}")
    print(mdf.groupby(["dataset", "label", "split"]).size())


if __name__ == "__main__":
    main()
