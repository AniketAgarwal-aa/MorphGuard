#!/usr/bin/env python3
"""Acquire authorized, open-access external datasets for MorphGuard V4 research.

Downloads within budget (to data/external/, Git-ignored):
  1. bitmind/lfw (188 MB parquet) -> 1,500 genuine in-the-wild portraits with subject IDs
  2. gaunernst/ffhq-1024-wds (00000.tar, 971 MB, CC-BY-NC-SA-4.0) -> 1,000 genuine casual portraits
  3. OpenRL/DeepFakeFace (insight.zip, 1.08 GB, OpenRAIL) -> 1,500 InsightFace AI face-swapped portraits

Records SHA-256 checksums, provenance, and license metadata to
data/external/acquisition_manifest.json.
"""
from __future__ import annotations

import hashlib
import io
import json
import tarfile
import zipfile
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download
from PIL import Image

ROOT = Path(__file__).parents[1]
EXT_DIR = ROOT / "data/external"
EXT_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def acquire_lfw(max_images: int = 1500) -> dict:
    out_dir = EXT_DIR / "lfw"
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    pq_path = Path(
        hf_hub_download(
            repo_id="bitmind/lfw",
            filename="data/train-00000-of-00001.parquet",
            repo_type="dataset",
        )
    )
    df = pd.read_parquet(pq_path)
    records = []
    for idx, row in df.iterrows():
        if len(records) >= max_images:
            break
        img_obj = row.get("image")
        raw_bytes = img_obj["bytes"] if isinstance(img_obj, dict) and "bytes" in img_obj else None
        if raw_bytes is None:
            continue
        subj = str(row.get("name", f"lfw_{idx}")).replace(" ", "_").replace("/", "_")
        fname = f"{idx:05d}_{subj}.jpg"
        dest = img_dir / fname
        if not dest.exists():
            im = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
            im.save(dest, format="JPEG", quality=95)
        records.append({
            "image_path": str(dest.relative_to(ROOT)).replace("\\", "/"),
            "dataset": "LFW",
            "domain": "casual_wild",
            "label": "genuine",
            "subject_id": f"lfw_{subj}",
        })
    pd.DataFrame(records).to_csv(out_dir / "manifest.csv", index=False)
    print(f"[LFW] Extracted {len(records)} genuine images -> {img_dir}")
    return {
        "repo_id": "bitmind/lfw",
        "file": "data/train-00000-of-00001.parquet",
        "sha256": sha256_file(pq_path),
        "license": "LFW non-commercial research (public figures in the wild)",
        "extracted_count": len(records),
    }


def acquire_ffhq(max_images: int = 1000) -> dict:
    out_dir = EXT_DIR / "ffhq"
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    tar_path = Path(
        hf_hub_download(
            repo_id="gaunernst/ffhq-1024-wds",
            filename="00000.tar",
            repo_type="dataset",
        )
    )
    records = []
    with tarfile.open(tar_path, "r") as tf:
        for member in tf:
            if len(records) >= max_images:
                break
            if not member.isfile() or not member.name.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                continue
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            stem = Path(member.name).stem
            dest = img_dir / f"ffhq_{stem}.jpg"
            if not dest.exists():
                im = Image.open(io.BytesIO(fobj.read())).convert("RGB")
                # Save at 512x512 JPEG Q95 to save disk & speed up preprocessing while keeping high detail
                im = im.resize((512, 512), Image.Resampling.LANCZOS)
                im.save(dest, format="JPEG", quality=95)
            records.append({
                "image_path": str(dest.relative_to(ROOT)).replace("\\", "/"),
                "dataset": "FFHQ",
                "domain": "casual_wild",
                "label": "genuine",
                "subject_id": f"ffhq_{stem}",
            })
    pd.DataFrame(records).to_csv(out_dir / "manifest.csv", index=False)
    print(f"[FFHQ] Extracted {len(records)} genuine images -> {img_dir}")
    return {
        "repo_id": "gaunernst/ffhq-1024-wds",
        "file": "00000.tar",
        "sha256": sha256_file(tar_path),
        "license": "CC-BY-NC-SA-4.0 (NVlabs FFHQ)",
        "extracted_count": len(records),
    }


def acquire_deepfakeface_insight(max_images: int = 1500) -> dict:
    out_dir = EXT_DIR / "deepfakeface_insight"
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    zip_path = Path(
        hf_hub_download(
            repo_id="OpenRL/DeepFakeFace",
            filename="insight.zip",
            repo_type="dataset",
        )
    )
    records = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in sorted(zf.namelist()):
            if len(records) >= max_images:
                break
            if name.endswith("/") or not name.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                continue
            stem = Path(name).stem
            dest = img_dir / f"insight_{len(records):05d}_{stem}.jpg"
            if not dest.exists():
                with zf.open(name) as fobj:
                    im = Image.open(io.BytesIO(fobj.read())).convert("RGB")
                    im.save(dest, format="JPEG", quality=95)
            records.append({
                "image_path": str(dest.relative_to(ROOT)).replace("\\", "/"),
                "dataset": "DeepFakeFace_InsightFace",
                "domain": "ai_faceswap",
                "label": "faceswap",
                "subject_id": f"insight_{stem}",
            })
    pd.DataFrame(records).to_csv(out_dir / "manifest.csv", index=False)
    print(f"[DeepFakeFace/Insight] Extracted {len(records)} face-swap images -> {img_dir}")
    return {
        "repo_id": "OpenRL/DeepFakeFace",
        "file": "insight.zip",
        "sha256": sha256_file(zip_path),
        "license": "OpenRAIL (arXiv:2309.02218)",
        "extracted_count": len(records),
    }


def main() -> None:
    summary = {
        "lfw": acquire_lfw(1500),
        "ffhq": acquire_ffhq(1000),
        "deepfakeface_insight": acquire_deepfakeface_insight(1500),
    }
    out_path = EXT_DIR / "acquisition_manifest.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved acquisition manifest to {out_path}")


if __name__ == "__main__":
    main()
