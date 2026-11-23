import os
import sys
import shutil
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))

def sha256_file(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()

def prepare_kaggle_export():
    print("=== PREPARING KAGGLE MODELS EXPORT PACKAGE ===")
    
    export_dir = ROOT / "models/kaggle_export"
    if export_dir.exists():
        shutil.rmtree(export_dir)
        
    classical_dir = export_dir / "classical"
    deep_dir = export_dir / "deep_learning"
    meta_dir = export_dir / "metadata"
    
    classical_dir.mkdir(parents=True, exist_ok=True)
    deep_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)
    
    reg_path = ROOT / "models/metadata/model_registry.json"
    registry = json.loads(reg_path.read_text(encoding="utf-8"))
    
    shutil.copy2(reg_path, meta_dir / "model_registry.json")
    
    verified_count = 0
    package_manifest = []
    
    for m in registry.get("models", []):
        m_name = m["model_name"]
        art_rel = m["artifact_path"]
        src_path = ROOT / art_rel
        expected_hash = m["artifact_sha256"]
        framework = m.get("framework", "scikit-learn")
        
        if not src_path.exists():
            raise FileNotFoundError(f"Missing source artifact: {src_path}")
            
        actual_hash = sha256_file(src_path)
        assert actual_hash == expected_hash, f"Hash mismatch for {m_name}: {actual_hash} != {expected_hash}"
        
        target_dir = classical_dir if ".joblib" in art_rel else deep_dir
        dest_path = target_dir / Path(art_rel).name
        shutil.copy2(src_path, dest_path)
        
        # Also copy model metadata JSON
        stem = Path(art_rel).stem
        src_meta = ROOT / "models/metadata" / f"{stem}.json"
        if src_meta.exists():
            shutil.copy2(src_meta, meta_dir / f"{stem}.json")
            
        package_manifest.append({
            "model_name": m_name,
            "filename": dest_path.name,
            "path": str(dest_path.relative_to(export_dir)).replace("\\", "/"),
            "framework": framework,
            "size_bytes": dest_path.stat().st_size,
            "sha256": actual_hash,
            "calibrated_threshold": m.get("calibrated_threshold"),
            "accuracy": m.get("metrics", {}).get("accuracy"),
            "acer": m.get("metrics", {}).get("acer"),
            "roc_auc": m.get("metrics", {}).get("roc_auc")
        })
        verified_count += 1
        print(f"  + [{verified_count:2d}/21] Packaged: {m_name:<24} -> {dest_path.relative_to(export_dir)}")

    # Write manifest
    manifest_path = export_dir / "kaggle_package_manifest.json"
    manifest_path.write_text(json.dumps({
        "project": "MorphGuard",
        "version": "v3.2",
        "model_count": verified_count,
        "models": package_manifest
    }, indent=2), encoding="utf-8")
    
    # Generate Kaggle Model Metadata
    model_metadata = {
        "title": "MorphGuard — Biometric Facial Morph Attack Detection",
        "slug": "morphguard-mad",
        "subtitle": "21 Classical, Ensemble, and Deep PyTorch Models for Facial Morph Attack Detection (ISO/IEC 30107-3)",
        "isPrivate": False,
        "description": (
            "MorphGuard is a comprehensive biometric facial morph attack detection (MAD) platform.\n\n"
            "This package contains all 21 trained models evaluated under ISO/IEC 30107-3 protocols "
            "with zero subject-identity leakage across splits.\n\n"
            "- 14 Classical / Ensemble models (SVM, Random Forest, HistGradientBoosting, ExtraTrees, Logistic Regression, Voting, Stacking)\n"
            "- 7 Deep Neural Networks (Custom CNN, ResNet-18/34/50, EfficientNet-B0, MobileNet-V3-Small, DenseNet-121)\n\n"
            "Top baseline: Combined SVM (RBF) achieving 96.49% test accuracy, 0.0680 ACER, and 0.9878 ROC-AUC on 285 held-out samples."
        ),
        "licenses": [{"name": "other"}]
    }
    (export_dir / "model-metadata.json").write_text(json.dumps(model_metadata, indent=2), encoding="utf-8")
    
    instance_metadata = {
        "instanceSlug": "all-models",
        "framework": "other",
        "overview": "Full suite of 21 calibrated scikit-learn and PyTorch model checkpoints for facial morph attack detection.",
        "licenseSlug": "other"
    }
    (export_dir / "model-instance-metadata.json").write_text(json.dumps(instance_metadata, indent=2), encoding="utf-8")
    
    # Generate Kaggle README.md
    readme_content = """# MorphGuard V3.2 — Kaggle Models Repository

## Biometric Facial Morph Attack Detection (ISO/IEC 30107-3)

MorphGuard is an open-source biometric presentation attack detection research platform. This package contains **all 21 trained machine learning and deep learning models** developed for detecting digital and print-scan facial morph attacks.

### Authoritative Model Performance (285 Held-Out Test Samples, Zero Leakage)

All models enforce the ISO/IEC 30107-3 decision rule:
$$\\text{Decision} = \\begin{cases} \\text{MORPHED}, & P(\\text{Morphed}) \\ge \\tau^* \\\\ \\text{GENUINE}, & P(\\text{Morphed}) < \\tau^* \\end{cases}$$

| Model Name | Framework | Input Feature | Calibrated $\\tau^*$ | Accuracy | ACER | ROC-AUC |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **combined_svm** | scikit-learn | 6,103D Combined | **0.0051** | **96.49%** | **0.0680** | **0.9878** |
| **hog_svm** | scikit-learn | 6,084D HOG | **0.0040** | 96.14% | 0.0899 | 0.9867 |
| **logistic_regression** | scikit-learn | 6,103D Combined | **0.0016** | 96.14% | 0.0965 | 0.9769 |
| **hist_gradient_boosting**| scikit-learn | 6,103D Combined | **0.0006** | 96.14% | 0.0965 | 0.9911 |
| **extra_trees** | scikit-learn | 6,103D Combined | **0.2526** | 95.44% | 0.1140 | 0.9950 |
| **rf_combined** | scikit-learn | 6,103D Combined | **0.2670** | 95.09% | 0.1228 | 0.9879 |
| **linear_svm** | scikit-learn | 6,103D Combined | **0.0010** | 95.09% | 0.1162 | 0.9675 |
| **efficientnet_b0** | PyTorch | 224×224×3 RGB | **0.0032** | **91.58%** | **0.0987** | **0.9631** |
| **voting_ensemble** | scikit-learn | 5D GLCM | **0.1631** | 89.12% | 0.1535 | 0.8688 |
| **stacking_ensemble** | scikit-learn | 5D GLCM | **0.4435** | 88.07% | 0.1338 | 0.9044 |
| **custom_cnn** | PyTorch | 224×224×3 RGB | **0.5000** | 87.72% | 0.1096 | 0.9601 |
| **lbp_svm** | scikit-learn | 10D LBP | **0.0917** | 82.46% | 0.2083 | 0.8503 |
| **mobilenet_v3_small** | PyTorch | 224×224×3 RGB | **0.9318** | 80.00% | 0.5000 | 0.1632 |
| **lda** | scikit-learn | 5D GLCM | **0.5580** | 76.49% | 0.1996 | 0.8690 |
| **resnet18** | PyTorch | 224×224×3 RGB | **6.64e-06** | 71.23% | 0.3180 | 0.8121 |
| **densenet121** | PyTorch | 224×224×3 RGB | **0.0060** | 63.86% | 0.2917 | 0.8089 |
| **resnet34** | PyTorch | 224×224×3 RGB | **0.3113** | 62.11% | 0.2434 | 0.8841 |
| **gaussian_nb** | scikit-learn | 5D GLCM | **0.3712** | 60.35% | 0.3004 | 0.8560 |
| **glcm_rf** | scikit-learn | 5D GLCM | **0.4196** | 52.98% | 0.3202 | 0.9058 |
| **resnet50** | PyTorch | 224×224×3 RGB | **0.0007** | 48.77% | 0.3596 | 0.8045 |
| **knn** | scikit-learn | 5D GLCM | **0.5921** | 37.54% | 0.4167 | 0.6682 |

### Package Structure

```
models/kaggle_export/
├── classical/            # 14 Scikit-learn .joblib models
├── deep_learning/        # 7 PyTorch .pt model weights
├── metadata/             # Model JSON metadata and registry
└── kaggle_package_manifest.json
```

### Usage with kagglehub

```python
import kagglehub
import joblib

# Download the model files
path = kagglehub.model_download("<owner>/morphguard-mad/other/all-models")
print("Downloaded model files to:", path)

# Load Combined SVM (optimal baseline)
model = joblib.load(f"{path}/classical/combined_svm.joblib")
```

### Research Covenants & Non-Commercial Licence
Model weights trained on MONOT and ONOT research datasets. Released under non-commercial research licence covenants.
"""
    (export_dir / "README.md").write_text(readme_content, encoding="utf-8")
    
    print(f"\n--> Successfully built complete Kaggle Models export package at: {export_dir}")
    print(f"--> Total verified models: {verified_count}/21")

if __name__ == "__main__":
    prepare_kaggle_export()
