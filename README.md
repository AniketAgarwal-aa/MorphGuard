# MorphGuard — Biometric Facial Morph Attack Detection Platform

[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/downloads/release/python-31011/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5+-ee4c2c.svg)](https://pytorch.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.5+-f89939.svg)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40+-FF4B4B.svg)](https://streamlit.io/)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models%20(Public)-yellow)](https://huggingface.co/AniketAgarwal-aa/MorphGuard-Models)
[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc/4.0/)

> **MorphGuard** is an open-source biometric research platform and software framework engineered for **No-Reference Facial Morph Attack Detection (MAD)**. Adhering to the **ISO/IEC 30107-3** evaluation methodology, MorphGuard benchmarks **21 machine learning and deep convolutional architectures** calibrated to minimize Average Classification Error Rate (ACER) with **zero subject-identity leakage** across splits.

---

## Quick Navigation

| Resource | Canonical Location | Description |
| :--- | :--- | :--- |
| **Live Web Application** | [morphguard.streamlit.app](https://morphguard.streamlit.app/) | Interactive 14-page deployment on Streamlit Cloud |
| **Model Hub (Hugging Face)** | [AniketAgarwal-aa/MorphGuard-Models](https://huggingface.co/AniketAgarwal-aa/MorphGuard-Models) | Public hosting for all 21 model checkpoints & metadata |
| **Kaggle Models Package** | `models/kaggle_export/` | Staged Kaggle Models export package with automated publisher |
| **Source Repository** | [github.com/AniketAgarwal-aa/MorphGuard](https://github.com/AniketAgarwal-aa/MorphGuard) | Python package, Streamlit UI, verification suites |
| **Canonical Metrics** | [reports/FINAL_CANONICAL_21_MODEL_METRICS.md](reports/FINAL_CANONICAL_21_MODEL_METRICS.md) | Held-out 285-sample benchmark results |

---

## 1. Problem Statement & Research Objectives

Facial morphing attacks present a severe threat to electronic Machine Readable Travel Documents (eMRTD) and Automated Border Control (ABC) gates. By blending facial features from two distinct identities into a single photographic credential, an unauthorized traveler can match the enrolled biometric token of an accomplice.

Detecting single-image facial morphs without an original reference gallery image (**No-Reference MAD**) requires identifying subtle high-frequency blending boundaries, spatial texture anomalies, and micro-compression discrepancies.

MorphGuard addresses this challenge through six core objectives:
1. **Corpus Ingestion & Caching:** Ingested and cached feature vectors across **46,792 images** from the MONOT and ONOT research corpora (3.39 GB NPZ cache).
2. **Ground-Truth Provenance Isolation:** Isolated **1,197 rigorously verified records** with ground truth, quarantining 45,595 unreviewed images in an unlabelled research reserve to prevent label noise.
3. **Leakage-Safe Partitioning:** Partitioned subjects using graph connected-components, guaranteeing **strictly zero subject identity overlap** between training (591), validation (321), and test (285) splits.
4. **21-Model Benchmark:** Trained and evaluated 14 classical/ensemble estimators and 7 deep neural networks.
5. **Validation-Calibrated Thresholds:** Derived optimal decision thresholds ($\tau^*$) exclusively on the 321-sample validation split by minimizing ACER.
6. **Defensive Interactive Deployment:** Developed a 14-page modern Streamlit interface with bidirectional theme support, strict input validation, and zero biometric persistence.

---

## 2. System Architecture

```mermaid
flowchart TD
    subgraph Client ["Client Interface"]
        A["Input Facial Image (JPG/PNG)"] --> B["Upload Validator (<= 10MB)"]
    end

    subgraph Preprocessing ["Defensive Preprocessing Gate"]
        B --> C["OpenCV Haar Cascade Face Detector"]
        C -->|No Face| D["Return: FACE NOT DETECTED"]
        C -->|Face Found| E["Extract 224x224 RGB Face Crop (15% Padding)"]
        E --> F["Quality Assessment: Blur / Brightness / Contrast"]
    end

    subgraph FeaturePipeline ["Dual Processing Modalities"]
        F --> G["Multi-Scale Texture Extractors"]
        G --> G1["LBP (10D)"]
        G --> G2["HOG (6,084D)"]
        G --> G3["GLCM (5D)"]
        G1 & G2 & G3 --> H["Combined Vector (6,103D)"]
        
        F --> I["Deep CNN Tensor Preprocessing (ImageNet Norm)"]
    end

    subgraph ModelServing ["21-Model Inference Engine"]
        H --> J["14 Scikit-Learn Classifiers / Ensembles"]
        I --> K["7 PyTorch Deep CNN Backbones"]
        J & K --> L["Estimated Morph-Class Probability P(Morphed)"]
    end

    subgraph DecisionEngine ["ISO/IEC 30107-3 Decision Gate"]
        L --> M{"P(Morphed) >= tau*"}
        M -->|Yes| N["Verdict: MORPH ATTACK DETECTED"]
        M -->|No| O["Verdict: BONA FIDE / GENUINE"]
    end

    subgraph ModelDistribution ["Model Hosting & Distribution"]
        HF[("Hugging Face Model Hub (Public)") - Production Runtime Loader]
        KG[("Kaggle Models Package") - Secondary Distribution]
        HF -.-> ModelServing
        KG -.-> ModelServing
    end
```

---

## 3. Authoritative 21-Model Benchmark (Held-Out Test Set: 285 Samples)

Every model strictly enforces the ISO/IEC 30107-3 decision rule:
$$\text{Decision} = \begin{cases} \text{MORPHED}, & \text{if } P(\text{Morphed}) \ge \tau^* \\ \text{GENUINE}, & \text{if } P(\text{Morphed}) < \tau^* \end{cases}$$

All thresholds ($\tau^*$) were frozen on the independent 321-sample validation split. Metrics below reflect evaluation on **285 unseen test samples** (228 morphed attacks, 57 genuine captures):

| # | Architecture | Framework | Feature Space | Calibrated $\tau^*$ | Test Accuracy | ACER | APCER | BPCER | ROC-AUC |
| :-: | :--- | :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | **combined_svm** | scikit-learn | 6,103D Combined | **0.0051** | **96.49%** | **0.0680** | 0.0132 | 0.1228 | **0.9878** |
| 2 | **hog_svm** | scikit-learn | 6,084D HOG | **0.0040** | 96.14% | 0.0899 | 0.0044 | 0.1754 | 0.9867 |
| 3 | **logistic_regression** | scikit-learn | 6,103D Combined | **0.0016** | 96.14% | 0.0965 | 0.0000 | 0.1930 | 0.9769 |
| 4 | **hist_gradient_boosting**| scikit-learn | 6,103D Combined | **0.0006** | 96.14% | 0.0965 | 0.0000 | 0.1930 | 0.9911 |
| 5 | **extra_trees** | scikit-learn | 6,103D Combined | **0.2526** | 95.44% | 0.1140 | 0.0000 | 0.2281 | 0.9950 |
| 6 | **rf_combined** | scikit-learn | 6,103D Combined | **0.2670** | 95.09% | 0.1228 | 0.0000 | 0.2456 | 0.9879 |
| 7 | **linear_svm** | scikit-learn | 6,103D Combined | **0.0010** | 95.09% | 0.1162 | 0.0044 | 0.2281 | 0.9675 |
| 8 | **efficientnet_b0** | PyTorch | 224×224×3 RGB | **0.0032** | **91.58%** | **0.0987** | 0.0746 | 0.1228 | **0.9631** |
| 9 | **voting_ensemble** | scikit-learn | 5D GLCM | **0.1631** | 89.12% | 0.1535 | 0.0789 | 0.2281 | 0.8688 |
| 10 | **stacking_ensemble**| scikit-learn | 5D GLCM | **0.4435** | 88.07% | 0.1338 | 0.1096 | 0.1579 | 0.9044 |
| 11 | **custom_cnn** | PyTorch | 224×224×3 RGB | **0.5000** | 87.72% | 0.1096 | 0.1316 | 0.0877 | 0.9601 |
| 12 | **lbp_svm** | scikit-learn | 10D LBP | **0.0917** | 82.46% | 0.2083 | 0.1535 | 0.2632 | 0.8503 |
| 13 | **mobilenet_v3_small**| PyTorch | 224×224×3 RGB | **0.9318** | 80.00% | 0.5000 | 0.0000 | 1.0000 | 0.1632 |
| 14 | **lda** | scikit-learn | 5D GLCM | **0.5580** | 76.49% | 0.1996 | 0.2588 | 0.1404 | 0.8690 |
| 15 | **resnet18** | PyTorch | 224×224×3 RGB | **6.64e-06** | 71.23% | 0.3180 | 0.2675 | 0.3684 | 0.8121 |
| 16 | **densenet121** | PyTorch | 224×224×3 RGB | **0.0060** | 63.86% | 0.2917 | 0.4079 | 0.1754 | 0.8089 |
| 17 | **resnet34** | PyTorch | 224×224×3 RGB | **0.3113** | 62.11% | 0.2434 | 0.4693 | 0.0175 | 0.8841 |
| 18 | **gaussian_nb** | scikit-learn | 5D GLCM | **0.3712** | 60.35% | 0.3004 | 0.4605 | 0.1404 | 0.8560 |
| 19 | **glcm_rf** | scikit-learn | 5D GLCM | **0.4196** | 52.98% | 0.3202 | 0.5702 | 0.0702 | 0.9058 |
| 20 | **resnet50** | PyTorch | 224×224×3 RGB | **0.0007** | 48.77% | 0.3596 | 0.6140 | 0.1053 | 0.8045 |
| 21 | **knn** | scikit-learn | 5D GLCM | **0.5921** | 37.54% | 0.4167 | 0.7632 | 0.0702 | 0.6682 |

> [!IMPORTANT]
> **Understanding the Combined SVM Threshold ($\tau^* = 0.0051$):**  
> In RBF SVMs and Platt-scaled linear models, genuine captures produce raw morph probability estimates concentrated near zero ($\approx 10^{-4}$ to $10^{-3}$), while morphed attack captures score significantly higher ($> 0.01$). Evaluating with a naive default threshold of $0.5000$ yields severe false rejections (21.05% test accuracy). Minimizing ACER on the independent validation split yielded the mathematically optimal threshold $\tau^* = 0.0051$.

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

# Run PyTest regression suite (26/26 tests passing)
pytest tests/test_core.py tests/test_parity_regression.py -v

# Run 14-page Streamlit compilation and inference tests
python scripts/run_acceptance_tests.py

# Run full 21-model production parity audit
python scripts/verify_full_production_parity.py
```

### Launching the Streamlit Application Locally

```powershell
streamlit run app/main.py
```
Open `http://localhost:8501` in your browser.

---

## 5. Application Structure & Navigation

The Streamlit web interface is structured into **6 intuitive functional groups** containing **14 modular pages**:

```text
MorphGuard Navigation
├── OVERVIEW
│   ├── Executive Dashboard (pages/overview.py)
│   └── About MorphGuard (pages/about.py)
├── ANALYSIS
│   └── Face Morph Analysis (pages/1_Face_Morph_Analysis.py)
├── MODELS & BENCHMARKS
│   ├── Model Benchmark (pages/2_Model_Comparison.py)
│   ├── Model Insights (pages/3_Explainability.py)
│   └── Research Experiments (pages/5_Research_Experiments.py)
├── DATA & METHODOLOGY
│   ├── Dataset Explorer (pages/4_Dataset_Explorer.py)
│   ├── Detection Methodology (pages/6_Methodology.py)
│   └── System Architecture (pages/how_it_works.py)
├── DOCUMENTATION
│   ├── Technology Deep Dive (pages/models_technology.py)
│   ├── Technical Documentation (pages/technical_documentation.py)
│   └── Limitations & Privacy (pages/7_Limitations_And_Info.py)
└── GOVERNANCE & REVIEW
    ├── Annotation Review (pages/annotation_review.py)
    └── Dataset Governance (pages/datasets.py)
```

### Demonstration Fixtures & Zero Biometric Exposure
To enable out-of-the-box evaluation on both local and cloud deployments without distributing restricted dataset images, MorphGuard includes two **100% procedurally synthesized benchmark fixtures** in `app/assets/demo_samples/`:
- `sample_a_synthetic_genuine.png`: Synthetic non-biological face geometry.
- `sample_b_synthetic_morph.png`: Synthetic procedural blend artifact fixture.

These demonstration fixtures satisfy OpenCV Haar Cascade face detection, allowing full end-to-end evaluation with **zero risk of biometric identity exposure**.

---

## 6. Model Hosting & Distribution

### 1. Hugging Face Model Hub (Primary Cloud Runtime Source)
- **Repository:** [`AniketAgarwal-aa/MorphGuard-Models`](https://huggingface.co/AniketAgarwal-aa/MorphGuard-Models)
- **Visibility:** **PUBLIC**
- **Revision:** `ca3e7399924818e118b464d145b06b95a9e7e898`
- **Integrity:** All 42 remote LFS SHA-256 hashes matched byte-for-byte against local artifacts. Token-independent anonymous downloads are verified.

### 2. Kaggle Models (Secondary Distribution Package)
- **Staging Directory:** `models/kaggle_export/`
- **Tooling Installed:** `kaggle` (1.7.4.5) and `kagglehub` (1.0.2).
- **Automated Upload Script:** `scripts/publish_to_kaggle.py`.
- **Publication Requirement:** Requires user token at `~/.kaggle/kaggle.json`.

---

## 7. Ethical Governance & Research Licensing

- **Original Application Code:** The MorphGuard codebase, Streamlit interface, and evaluation scripts are released for non-commercial academic research and educational evaluation.
- **Biometric Datasets (MONOT & ONOT):** Available strictly under **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)** covenants.
- **Trained Model Weights:** Model checkpoints trained on representations derived from MONOT/ONOT inherit non-commercial research terms (`license: other / non-commercial-research`). Commercial deployment is strictly prohibited without authorization from the primary dataset authors.
- **GDPR Article 9 Compliance:** MorphGuard operates as an in-memory evaluation pipeline. No biometric data, facial photographs, or private identities are written to persistent external databases.
- **Operational Status:** MorphGuard is an experimental academic prototype and is not certified for operational border-control deployment under ISO/IEC 19794-5.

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
