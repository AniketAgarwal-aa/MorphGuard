# MorphGuard — Biometric Facial Morph Attack Detection Platform

[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/downloads/release/python-31011/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5+-ee4c2c.svg)](https://pytorch.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.5+-f89939.svg)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40+-FF4B4B.svg)](https://streamlit.io/)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models%20(Public)-yellow)](https://huggingface.co/AniketAgarwal-aa/MorphGuard-Models)
[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](LICENSE)
[![Model Weights: Non-Commercial Research](https://img.shields.io/badge/Weights-Non--Commercial%20Research-orange.svg)](#7-ethical-governance-privacy--licensing)

> **MorphGuard** is an open-source biometric research platform and software framework engineered for **No-Reference Facial Morph Attack Detection (MAD)**. Adhering to the **ISO/IEC 30107-3** evaluation methodology, MorphGuard benchmarks **21 machine learning and deep convolutional architectures** calibrated to minimize Average Classification Error Rate (ACER) with **zero subject-identity leakage** across data splits.

---

## Quick Navigation

| Resource | Canonical Location | Description |
| :--- | :--- | :--- |
| **Live Web Application** | [morphguard.streamlit.app](https://morphguard.streamlit.app/) | Interactive 14-page deployment on Streamlit Cloud |
| **Model Hub (Hugging Face)** | [AniketAgarwal-aa/MorphGuard-Models](https://huggingface.co/AniketAgarwal-aa/MorphGuard-Models) | Public hosting for all 21 model checkpoints & metadata |
| **Kaggle Models Package** | `models/kaggle_export/` | Staged Kaggle Models export package with automated publisher |
| **Source Repository** | [github.com/AniketAgarwal-aa/MorphGuard](https://github.com/AniketAgarwal-aa/MorphGuard) | Python package, Streamlit UI, verification suites |
| **Canonical Metrics** | [reports/FINAL_CANONICAL_21_MODEL_METRICS.md](reports/FINAL_CANONICAL_21_MODEL_METRICS.md) | Held-out 285-sample benchmark results |
| **Project Closure Report** | [reports/MORPHGUARD_V3_2_FINAL_PROJECT_CLOSURE.md](reports/MORPHGUARD_V3_2_FINAL_PROJECT_CLOSURE.md) | Comprehensive V3.2 verification audit |

---

## 1. Problem Statement & Research Objectives

Facial morphing attacks present a critical vulnerability in electronic Machine Readable Travel Documents (eMRTD) and Automated Border Control (ABC) gates. By blending facial features from two distinct identities into a single photographic credential, an unauthorized traveler can match the enrolled biometric token of an accomplice.

Detecting single-image facial morphs without an original reference gallery image (**No-Reference MAD**) requires identifying subtle high-frequency blending boundaries, spatial texture anomalies, and micro-compression discrepancies.

MorphGuard addresses this challenge through six core research objectives:
1. **Corpus Ingestion & Feature Caching:** Ingested and cached multi-scale feature vectors across **46,792 images** from the MONOT and ONOT research corpora (3.39 GB NPZ cache).
2. **Ground-Truth Provenance Isolation:** Isolated **1,197 rigorously reviewed records** with validated ground truth, quarantining 45,595 unreviewed images in an unlabelled research reserve to eliminate label noise.
3. **Leakage-Safe Subject Partitioning:** Partitioned subjects using graph connected-components, guaranteeing **strictly zero subject identity overlap** between training (591), validation (321), and test (285) splits to prevent identity leakage.
4. **21-Model Comparative Benchmark:** Trained and evaluated 14 classical/ensemble estimators and 7 deep convolutional neural networks.
5. **Validation-Calibrated Decision Thresholds:** Derived optimal operating thresholds ($\tau^*$) exclusively on the 321-sample validation split by minimizing ACER.
6. **Defensive Interactive Deployment:** Developed a 14-page modern Streamlit interface with bidirectional theme support, strict input validation, in-memory execution, and synthetic demonstration fixtures.

---

## 2. System Architecture

```mermaid
flowchart TD
    subgraph UI ["Client Interface"]
        UI_A["Input Facial Image (JPG / PNG)"] --> UI_B["Upload Validation (Size <= 10 MB)"]
    end

    subgraph Preproc ["Defensive Preprocessing Gate"]
        UI_B --> P_Detect["OpenCV Haar Cascade Face Detector"]
        P_Detect -->|No Face Detected| P_Fail["Error: Face Not Detected"]
        P_Detect -->|Face Located| P_Crop["Extract 224x224 Face Crop (15% Padding)"]
        P_Crop --> P_Quality["Quality Checks: Blur, Brightness, Contrast"]
    end

    subgraph FeaturePipeline ["Dual Representation Modalities"]
        P_Quality --> FP_Class["Classical Feature Extractors"]
        P_Quality --> FP_Deep["PyTorch Preprocessing (ImageNet Normalization)"]

        FP_Class --> F_HOG["HOG (6,084D)"]
        FP_Class --> F_LBP["LBP (10D)"]
        FP_Class --> F_GLCM["GLCM (5D)"]
        
        F_HOG --> F_Comb["Combined Feature Vector (6,103D)"]
        F_LBP --> F_Comb
        F_GLCM --> F_Comb
    end

    subgraph ModelServing ["21-Model Inference Engine"]
        F_Comb --> M_Comb["6 Combined Feature Models (Combined SVM, LogReg, HistGB, ExtraTrees, RF, LinearSVM)"]
        F_HOG --> M_HOG["1 HOG Model (HOG SVM)"]
        F_LBP --> M_LBP["1 LBP Model (LBP SVM)"]
        F_GLCM --> M_GLCM["6 GLCM Models (GaussianNB, GLCM RF, KNN, LDA, Voting, Stacking)"]
        FP_Deep --> M_Deep["7 PyTorch Deep CNN Backbones (EfficientNet-B0, Custom CNN, ResNets, DenseNet, MobileNet)"]

        M_Comb --> M_Prob["Estimated Morph Probability P(Morphed)"]
        M_HOG --> M_Prob
        M_LBP --> M_Prob
        M_GLCM --> M_Prob
        M_Deep --> M_Prob
    end

    subgraph DecisionGate ["ISO/IEC 30107-3 Decision Gate"]
        M_Prob --> D_Thresh{"P(Morphed) >= Calibrated Threshold tau*"}
        D_Thresh -->|Yes| D_Morph["Verdict: MORPH ATTACK DETECTED"]
        D_Thresh -->|No| D_Bona["Verdict: BONA FIDE / GENUINE"]
    end

    subgraph Distribution ["Model Hosting & Distribution"]
        HF["Hugging Face Model Hub (Public)<br>Primary Production Runtime Source"]
        KG["Kaggle Models Package<br>Staged Secondary Distribution Bundle"]
        HF -.->|Automated Checkpoint Download| ModelServing
    end
```

---

## 3. Authoritative 21-Model Scientific Benchmark

Every model enforces the ISO/IEC 30107-3 decision rule:

$$\text{Decision} = \begin{cases} \text{MORPH ATTACK DETECTED}, & \text{if } P(\text{Morphed}) \ge \tau^* \\ \text{BONA FIDE / GENUINE}, & \text{if } P(\text{Morphed}) < \tau^* \end{cases}$$

All operating thresholds ($\tau^*$) were frozen on the independent **321-sample validation split** (248 morphed, 73 genuine) by minimizing ACER. Metrics below reflect evaluation on the **held-out test split of 285 samples** (228 morphed attacks, 57 bona fide captures):

| # | Architecture | Framework | Feature Space | Calibrated $\tau^*$ | Test Accuracy | APCER | BPCER | ACER | ROC-AUC |
| :-: | :--- | :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | **combined_svm** | scikit-learn | 6,103D Combined | **0.0051** | **96.49%** | 0.0132 | 0.1228 | **0.0680** | **0.9878** |
| 2 | **hog_svm** | scikit-learn | 6,084D HOG | **0.0040** | 96.14% | 0.0044 | 0.1754 | **0.0899** | 0.9867 |
| 3 | **hist_gradient_boosting**| scikit-learn | 6,103D Combined | **0.0006** | 96.14% | 0.0000 | 0.1930 | **0.0965** | 0.9911 |
| 4 | **logistic_regression** | scikit-learn | 6,103D Combined | **0.0016** | 96.14% | 0.0000 | 0.1930 | **0.0965** | 0.9769 |
| 5 | **efficientnet_b0** | PyTorch | 224×224×3 RGB | **0.0032** | **91.58%** | 0.0746 | 0.1228 | **0.0987** | **0.9631** |
| 6 | **custom_cnn** | PyTorch | 224×224×3 RGB | **0.5000** | 87.72% | 0.1316 | 0.0877 | **0.1096** | 0.9601 |
| 7 | **extra_trees** | scikit-learn | 6,103D Combined | **0.2526** | 95.44% | 0.0000 | 0.2281 | **0.1140** | 0.9950 |
| 8 | **linear_svm** | scikit-learn | 6,103D Combined | **0.0010** | 95.09% | 0.0044 | 0.2281 | **0.1162** | 0.9675 |
| 9 | **rf_combined** | scikit-learn | 6,103D Combined | **0.2670** | 95.09% | 0.0000 | 0.2456 | **0.1228** | 0.9879 |
| 10 | **stacking_ensemble**| scikit-learn | 5D GLCM | **0.4435** | 88.07% | 0.1096 | 0.1579 | **0.1338** | 0.9044 |
| 11 | **voting_ensemble** | scikit-learn | 5D GLCM | **0.1631** | 89.12% | 0.0789 | 0.2281 | **0.1535** | 0.8688 |
| 12 | **lda** | scikit-learn | 5D GLCM | **0.5580** | 76.49% | 0.2588 | 0.1404 | **0.1996** | 0.8690 |
| 13 | **lbp_svm** | scikit-learn | 10D LBP | **0.0917** | 82.46% | 0.1535 | 0.2632 | **0.2083** | 0.8503 |
| 14 | **resnet34** | PyTorch | 224×224×3 RGB | **0.3113** | 62.11% | 0.4693 | 0.0175 | **0.2434** | 0.8841 |
| 15 | **densenet121** | PyTorch | 224×224×3 RGB | **0.0060** | 63.86% | 0.4079 | 0.1754 | **0.2917** | 0.8089 |
| 16 | **gaussian_nb** | scikit-learn | 5D GLCM | **0.3712** | 60.35% | 0.4605 | 0.1404 | **0.3004** | 0.8560 |
| 17 | **resnet18** | PyTorch | 224×224×3 RGB | **6.64e-06** | 71.23% | 0.2675 | 0.3684 | **0.3180** | 0.8121 |
| 18 | **glcm_rf** | scikit-learn | 5D GLCM | **0.4196** | 52.98% | 0.5702 | 0.0702 | **0.3202** | 0.9058 |
| 19 | **resnet50** | PyTorch | 224×224×3 RGB | **0.0007** | 48.77% | 0.6140 | 0.1053 | **0.3596** | 0.8045 |
| 20 | **knn** | scikit-learn | 5D GLCM | **0.5921** | 37.54% | 0.7632 | 0.0702 | **0.4167** | 0.6682 |
| 21 | **mobilenet_v3_small**| PyTorch | 224×224×3 RGB | **0.9318** | 80.00% | 0.0000 | 1.0000 | **0.5000** | 0.1632 |

> [!IMPORTANT]
> **Understanding the Combined SVM Operating Threshold ($\tau^* = 0.0051$):**  
> Under Platt-calibrated RBF SVMs, bona fide facial captures yield raw morph probability estimates concentrated near zero ($\approx 10^{-4}$ to $10^{-3}$), while morphed attack captures score higher ($> 0.005$). Applying a naive uncalibrated threshold of $0.5000$ results in severe false acceptance of attacks (APCER = 98.68%, misclassifying 225 of 228 morphed attacks). Calibrating $\tau^* = 0.0051$ on the independent validation split aligns the operational decision boundary with the empirical distribution, detecting 225 of 228 morphed attacks (APCER = 1.32%) and achieving **96.49% test accuracy** and **0.0680 ACER**.

---

## 4. Quick Start & Local Reproduction

### Prerequisites
- Python 3.10.x
- Git

### Installation

```powershell
# 1. Clone repository
git clone https://github.com/AniketAgarwal-aa/MorphGuard.git
cd MorphGuard

# 2. Set up virtual environment
python -m venv .venv

# Windows activation:
.\.venv\Scripts\Activate.ps1
# Linux/macOS activation:
# source .venv/bin/activate

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### Running Automated Test Suites

```powershell
# Set PYTHONPATH
$env:PYTHONPATH = "src"  # Windows PowerShell
# export PYTHONPATH="src" # Linux/macOS

# Run PyTest regression suite (34/34 tests passing locally; use `-m "not private_data"` for public CI)
pytest tests/test_core.py tests/test_parity_regression.py -v

# Run 14-page Streamlit compilation and inference tests
python scripts/run_acceptance_tests.py

# Run full 21-model production parity audit
python scripts/verify_full_production_parity.py

# Run Kaggle package dry-run verification
python scripts/publish_to_kaggle.py --dry-run

# Run private local user-image acceptance (paths kept local, never committed)
python scripts/verify_user_acceptance_images.py --genuine "<path_a>" "<path_b>" --faceswap "<path_c>"
```

### Scope & Domain Limitations
- **Morph Attacks vs. AI Face Swaps:** MorphGuard models are trained and calibrated on conventional facial morphs (MONOT/ONOT). AI face-swapping is a distinct manipulation family outside the validated training scope.
- **Acquisition Domain Shift:** Thresholds (e.g., Combined SVM $\tau^* = 0.0051$) were calibrated on standardized ICAO Doc 9303 / MONOT/ONOT portraits. Heavily compressed messaging-app thumbnails or blurred casual smartphone photos can shift texture scores across $\tau^*$ and trigger false positives.

### Launching the Streamlit Application Locally

```powershell
streamlit run app/main.py
```
Open `http://localhost:8501` in your browser.

---

## 5. Application Structure & Navigation

The Streamlit web interface is structured into **5 intuitive functional groups** containing **9 public pages**:

```text
MorphGuard Navigation
├── Home
│   └── Executive Dashboard (pages/overview.py)
├── Tools
│   └── Face Morph Analysis (pages/1_Face_Morph_Analysis.py)
├── Models
│   ├── Model Benchmark (pages/2_Model_Comparison.py)
│   └── Model Insights (pages/3_Explainability.py)
├── Datasets
│   ├── Dataset Explorer (pages/4_Dataset_Explorer.py)
│   └── Detection Methodology (pages/6_Methodology.py)
└── About
    ├── About MorphGuard (pages/about.py)
    ├── System Architecture (pages/how_it_works.py)
    └── Limitations & Privacy (pages/7_Limitations_And_Info.py)
```

### Synthetic Demonstration Fixtures
To enable immediate out-of-the-box evaluation on both local and cloud deployments without distributing restricted dataset images, MorphGuard includes two **procedurally synthesized benchmark fixtures** in `app/assets/demo_samples/`:
- `sample_a_synthetic_genuine.png`: Synthetic non-biological face geometry.
- `sample_b_synthetic_morph.png`: Synthetic procedural blend artifact fixture.

These fixtures allow testing of face detection, quality metrics, feature extraction, and inference pipelines without distributing private biometric dataset captures. Note that they serve to demonstrate software functionality and do not replace formal benchmark evaluation on standardized datasets.

---

## 6. Model Hosting & Distribution

### 1. Hugging Face Model Hub (Primary Cloud Runtime Source)
- **Repository:** [`AniketAgarwal-aa/MorphGuard-Models`](https://huggingface.co/AniketAgarwal-aa/MorphGuard-Models)
- **Visibility:** **PUBLIC**
- **Revision:** `ca3e7399924818e118b464d145b06b95a9e7e898`
- **Integrity:** All 42 remote LFS SHA-256 hashes matched byte-for-byte against local artifacts. Token-independent anonymous downloads are verified.

### 2. Kaggle Models (Secondary Distribution Package)
- **Staging Directory:** `models/kaggle_export/`
- **Integrity:** All 21 checkpoints cryptographically verified (~280 MB).
- **Publishing Tooling:** `scripts/publish_to_kaggle.py` (with `--dry-run` pre-flight support).
- **Publication Requirement:** Staged locally; remote publishing will target `<user>/morphguard-mad` upon configuring user credentials via `kaggle.json` or `KAGGLE_USERNAME` / `KAGGLE_KEY`.

---

## 7. Ethical Governance, Privacy & Licensing

- **Original Application Code:** Released under the **MIT License** (see [LICENSE](LICENSE)).
- **Trained Model Checkpoints:** Checkpoints trained on features derived from the MONOT and ONOT corpora inherit non-commercial academic research restrictions (`license: other / non-commercial-research`). Commercial deployment is prohibited without authorization from primary corpus creators.
- **Biometric Datasets (MONOT & ONOT):** Available strictly under **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)** covenants.
- **Pretrained Deep Backbones:** Standard PyTorch / Torchvision architectures (ResNet, DenseNet, EfficientNet, MobileNet) are governed by their respective upstream BSD-3-Clause and Apache 2.0 licenses.
- **Privacy Architecture:** MorphGuard operates as an in-memory evaluation pipeline. In standard operation, uploaded facial photographs are processed in volatile memory and not written to persistent external databases.
- **Operational Status:** MorphGuard is an experimental academic research prototype. Reported metrics reflect laboratory evaluations under ISO/IEC 30107-3 methodology and do not constitute formal commercial border-control certification.

---

## 8. Citation

If you use MorphGuard in your research, please cite:

```bibtex
@software{agarwal2026morphguard,
  author = {Agarwal, Aniket},
  title = {MorphGuard: Biometric Facial Morph Attack Detection Platform},
  year = {2026},
  version = {3.2},
  url = {https://github.com/AniketAgarwal-aa/MorphGuard}
}
```
