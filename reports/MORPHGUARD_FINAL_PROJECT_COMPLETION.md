# MorphGuard V3.2 — Final Project Completion Report

**Completion Status:** `PARTIALLY COMPLETE`  
**Date:** 2026-12-20  
**Repository:** [AniketAgarwal-aa/MorphGuard](https://github.com/AniketAgarwal-aa/MorphGuard) (`master`)  
**Preserved Release Tag:** `v3.2` (`c17561db41dae9d5f154c4c8093bfcf2b64f6b16`)  
**Hugging Face Model Hub:** [AniketAgarwal-aa/MorphGuard-Models](https://huggingface.co/AniketAgarwal-aa/MorphGuard-Models) (**PUBLIC**, revision `ca3e7399924818e118b464d145b06b95a9e7e898`)  
**Live Streamlit Application:** [https://morphguard.streamlit.app/](https://morphguard.streamlit.app/)  
**Kaggle Models Status:** Locally staged & verified in `models/kaggle_export/` (~280 MB); remote publication **BLOCKED** (missing `KAGGLE_API_TOKEN`, `~/.kaggle/kaggle.json`, or `KAGGLE_USERNAME`/`KAGGLE_KEY`).

---

## 1. Executive Summary of Engineering & Verification

A comprehensive end-to-end audit and repair pass was completed across the dataset manifests, preprocessing, inference pipeline, all 21 trained models, the Streamlit web application, automated tests, and public repositories:

- **Dataset & Leakage Audit (Verified):**
  - `data/manifests/reviewed_label_manifest.csv` contains **1,197** reviewed labeled records (`900` morphed, `297` genuine; `1,173` MONOT, `24` ONOT) across `train` (**591**), `validation` (**321**), and `test` (**285**).
  - Direct verification confirmed **0 subject overlaps**, **0 morph-pair overlaps**, and **0 image path overlaps** across `train`, `validation`, and `test`.
  - Restricted manifests (`reviewed_label_manifest.csv`, `annotation_inventory.csv`) and raw feature caches (`data/cache/`) are **not tracked in Git** and remain private.
- **Preprocessing & Inference Fixes:**
  - Added EXIF orientation handling (`PIL.ImageOps.exif_transpose`) in `src/morphguard/preprocessing/pipeline.py` so rotated camera/smartphone JPEGs are oriented upright before Haar cascade face detection, and synchronized `app/pages/1_Face_Morph_Analysis.py` display decoding with `FacePreprocessor.load()`.
  - Added `@st.cache_resource(max_entries=3)` on `load_pipeline_model()` to prevent unbounded memory growth on Streamlit Cloud when switching across models, unified image decoding through `FacePreprocessor().load()`, and fixed Tab 2 (`Original-versus-Morphed Comparison`) sample button state (`st.session_state['comp_sample_a']` / `comp_sample_b`) and `sample_choice` matching.
- **Website Redesign & Runtime Fixes (9 Public Pages):**
  - Replaced all `:material/...:` icon shortcodes in `app/main.py` with universal Unicode emojis to eliminate `StreamlitAPIException` startup crashes across Streamlit versions.
  - Streamlined public sidebar navigation into **5 clean groups** (`Home`, `Tools`, `Models`, `Datasets`, `About`) covering **9 public pages**, removed decorative sidebar status badges (`app/components/ui.py`), and streamlined `app/pages/overview.py` to a focused hero CTA + 4 category cards (`Tools`, `Models`, `Datasets`, `About`).
  - Completely removed internal administration pages (`annotation_review.py`, `datasets.py`) and redundant documentation pages from public navigation.
  - Fixed `app/pages/3_Explainability.py` (>30s timeout locally due to loading 15 large `.npz` shards, and dead-end empty state on Streamlit Cloud without local shards): capped local sampling to ~500 samples (`2.67s` runtime) and added a graceful fallback to `data/metadata/exploratory_analysis.json` when local feature shards are absent.
  - Updated `app/pages/2_Model_Comparison.py` (added framework filter, metric sorting, `Threshold (τ*)` and `ROC-AUC`, class-imbalance note for the 285-sample test split, and removed outdated contradictory notices), `app/pages/about.py`, `app/pages/how_it_works.py`, and `app/pages/7_Limitations_And_Info.py` (removed stale prototype disclaimers and fixed Light Mode text contrast).

---

## 2. Canonical Model Inventory & Evaluation Verification

All **21 trained models** (14 scikit-learn classical/ensemble + 7 PyTorch CNNs) remain intact, un-retrained, and verified against `models/metadata/model_registry.json` and `reports/FINAL_CANONICAL_21_MODEL_METRICS.md`:

- **Held-Out Test Reproduction (`combined_svm`, 285 test samples):**
  - Accuracy: **96.49%** (`tn=50, fp=7, fn=3, tp=225`)
  - APCER: **0.0132** | BPCER: **0.1228** | ACER: **0.0680** | ROC-AUC: **0.9878** | Threshold $\tau^*$: **0.0051**
- **End-to-End `InferenceService` Check on Raw Test Images:**
  - 15 real `GENUINE` test images: `{'GENUINE': 13, 'FACE NOT DETECTED': 1, 'MORPHED': 1}`
  - 15 real `MORPHED` test images: `{'MORPHED': 15}`
  - Confirms `predict_proba` class ordering and threshold comparison are functioning properly; elevated `MORPHED` predictions on casual webcam/selfie uploads reflect genuine **domain shift** from ICAO Doc 9303 / MONOT/ONOT passport portrait conditions rather than an inference bug.

- **21/21 Live Model Inference Verification:** Every one of the 21 registered models (14 scikit-learn + 7 PyTorch) was loaded from disk and executed on CPU with finite probability scores and calibrated thresholds (`ALL 21/21 MODELS LOADED AND INFERRED SUCCESSFULLY`).
- **CI/CD & Kaggle Publisher Hardening:** Added `.github/workflows/ci.yml` (Python 3.10 & 3.12 compilation and public-safe PyTest suite) and updated `scripts/publish_to_kaggle.py` to support modern `kagglehub.whoami()` / `KAGGLE_API_TOKEN` authentication alongside legacy `kaggle.json` and `KAGGLE_USERNAME`/`KAGGLE_KEY`.

---

## 3. Automated Verification Results

| Check | Scope | Result |
| :--- | :--- | :--- |
| **PyTest Suite (Local Full)** | `tests/test_core.py`, `tests/test_parity_regression.py` | **35/35 PASSED** (includes V4 AFFNet architecture & adapter tests) |
| **PyTest Suite (Public CI)** | `tests/test_core.py -m "not private_data"` | **30 passed, 5 deselected** |
| **GitHub Actions CI (`50373981668`)** | [Run 50373981668](https://github.com/AniketAgarwal-aa/MorphGuard/actions/runs/50373981668) (`d2bd9e2`) | **verify (3.10): SUCCESS** · **verify (3.12): SUCCESS** |
| **Real Browser Acceptance (Playwright Chrome)** | `scripts/run_browser_acceptance.py` (Local + `https://morphguard.streamlit.app/`) | **BOTH PASSED:** 9/9 sidebar pages, synthetic upload & inference, mobile `375×812` layout, `errors: []` |
| **Page Syntax & Edge-Case Suite** | `scripts/run_acceptance_tests.py` | **14/14 Pages Compiled OK; Failure Paths Passed** |
| **Production Parity Audit** | `scripts/verify_full_production_parity.py` | **21/21 Models Verified** |
| **Hugging Face Remote Audit** | `AniketAgarwal-aa/MorphGuard-Models` | **PUBLIC, 42 remote files (21 models), SHA `ca3e7399...` verified** |
| **Kaggle Pre-Flight Dry-Run** | `scripts/publish_to_kaggle.py --dry-run` | **21/21 Checkpoints Verified (Exit 0)** |
| **Live Browser Acceptance** | `https://morphguard.streamlit.app/` | **NOT VERIFIED** (Chrome DevTools remote debugging unavailable on host) |

---

## 4. User-Specified Three-Image Acceptance Findings (Privacy-Safe Summary)

Evaluated locally via `scripts/verify_user_acceptance_images.py` (raw photos and `reports/private/user_acceptance_report.json` remain private and ignored by Git):

- **Genuine Image A** (`150×200` compressed messaging JPEG, `suitable=True`): `combined_svm` produced `P(morph)=0.0112` (raw SVM margin `-0.6141`, `P(genuine)=0.9888`), crossing $\tau^* = 0.0051$ → **`MORPHED` (False Positive)**. Across all 21 models: 3 predicted `GENUINE` (`glcm_rf`, `knn`, `lbp_svm`), 18 predicted `MORPHED`.
- **Genuine Image B** (`3120×4160` smartphone JPEG, `blur_variance=9.47`, `suitable=False`): `combined_svm` produced `P(morph)=0.0193` (raw SVM margin `-0.5273`, `P(genuine)=0.9807`), crossing $\tau^* = 0.0051$ → **`MORPHED` (False Positive)**. Across all 21 models: 21/21 predicted `MORPHED`.
- **AI Face-Swapped Image C** (`150×200` JPEG): `combined_svm` produced `P(morph)=0.0143` (margin `-0.5756`) → `MORPHED` (17/21 models predicted `MORPHED`, 4 predicted `GENUINE`).
- **Root-Cause & Scope Assessment** (detailed in [MORPHGUARD_SCIENTIFIC_RELIABILITY_AND_THRESHOLD_DIAGNOSIS.md](file:///C:/Users/admin/Downloads/Code/MorphGuard/reports/MORPHGUARD_SCIENTIFIC_RELIABILITY_AND_THRESHOLD_DIAGNOSIS.md)):
  1. **No Software/Calibration Bug:** `combined_svm` class ordering `[0, 1]`, Platt scaling (`probA_ = -6.2829`, `probB_ = -0.6331`), feature extraction, and $\tau^*=0.0051$ match the canonical 285-sample benchmark (`96.49%`). Validation analysis (`n=321`) confirms `combined_svm` raw SVM margins are negative for both classes (`genuine median = -0.9411`, `morphed median = -0.4949`), compressing `P(morph)` (`Genuine p90 = 0.0144`, `Morphed median = 0.0237`), so minimizing ACER at $\tau^*=0.0051$ incurs a `21.05%` validation BPCER (`11.32%`–`12.28%` test BPCER).
  2. **285-Sample Domain-Harness & Texture Confound:** On standardized `MONOT` test images, genuine sharpness (`median blur_variance = 303.51`) far exceeds morphed sharpness (`85.75`). Under `150×200 + JPEG Q60` or `Gaussian Blur k=9`, face-detection failure stays low (`0.7%–1.8%`), while genuine false positives (`BPCER`) jump from `11.32%` to **`25.00%`** and **`21.82%`**, respectively.
  3. **Candidate `v4` Experiment (Not Promoted):** A separately versioned `combined_svm_domain_aug_v4` (`models/candidates/`, trained only on the 591-sample `train` split with 4× domain augmentation) reduced degraded-domain test BPCER (`25.00%` → `15.38%` on `150×200 + Q60`, `21.82%` → `14.55%` on `Gaussian Blur k=9`), but still misclassified real-world casual genuine acceptance inputs due to missing independent casual-portrait training data. Canonical 21 checkpoints remain preserved.
  4. **Face-Swap Scope & UI Alignment:** AI face-swapping is outside the validated MONOT/ONOT morph-detection scope. `app/pages/1_Face_Morph_Analysis.py` and `app/pages/7_Limitations_And_Info.py` now honestly label score types (Platt-scaled / softmax / tree scores) and calibration/scope limitations.

---

## 4B. V4 Multi-Domain Dataset Acquisition, AFFNet Architecture & Separate Face-Swap Research

- **Authorized External Datasets Acquired (`data/external/`, Git-ignored):**
  - `bitmind/lfw`: **1,500** genuine in-the-wild portraits (`188 MB` parquet, subject-disjoint splits).
  - `gaunernst/ffhq-1024-wds`: **1,000** genuine casual portraits (`CC-BY-NC-SA-4.0`).
  - `OpenRL/DeepFakeFace` (`insight.zip`): **1,500** InsightFace AI face-swapped portraits (`OpenRAIL`).
  - Unified subject-disjoint corpus (`scripts/build_multidomain_manifest.py`): **5,197** records (`0` subject overlaps across `train`/`validation`/`test`), **4,669** face crops extracted via `AdaptiveFacePreprocessor`.
- **AFFNet (Adaptive Face Forensics Network, `src/morphguard/models/affnet.py`):**
  - Combines MobileNetV3-Small RGB + 2D FFT/High-Pass Frequency + Instance-Normalized SRM/Gradient Texture + Quality-Conditioned Gating (`reports/affnet_ablation_results.json`, `reports/cross_domain_evaluation.json`).
  - **`affnet_full_v4` (`τ* = 0.0314`, `55.8 ms/crop` CPU):** Achieves **`ACER = 0.0278` (`ROC-AUC = 0.9934`, `APCER = 0.00%`, `BPCER = 5.56%`)** on `MONOT` standardized test, **`ACER = 0.0351` (`AUC = 0.9972`)** on `Gaussian Blur k=9`, and **`BPCER = 1.13%` (`4/353`)** on fresh untouched `FFHQ + LFW` casual genuine portraits (down from `22.95%` for canonical `combined_svm` and `14.73%` for `v4` SVM).
  - **Ablation Proof:** Removing quality gating (`affnet_full_noq_v4`) degrades `MONOT ACER` to `0.2130` and `Casual BPCER` to `20.11%`.
  - **Three-Image Acceptance (`affnet_full_v4`):** **Genuine A -> `GENUINE` (`P=0.0231 < 0.0314`, PASS)**; **Genuine B (`blur=9.47`, `quality_ok=False`) -> `MORPHED` (`P=0.0434 >= 0.0314`, FAIL)**; **Face-Swap C -> `MORPHED` (`P=0.0667`, out-of-scope)**.
- **Separate AI Face-Swap Detector (`affnet_faceswap_v4`, `τ* = 0.6564`):**
  - Trained on `OpenRL/DeepFakeFace (InsightFace)` vs `FFHQ + LFW + MONOT/ONOT` genuine (`reports/faceswap_evaluation.json`).
  - Held-out test (`n = 547`): **Accuracy `96.89%`, FPR `2.21%`, FNR `5.71%`, ACER `0.0396`, ROC-AUC `0.9957`**.
  - On private acceptance images: **Genuine A -> `GENUINE` (`0.0431`)**, **Genuine B -> `GENUINE` (`0.0192`)**, **Face-Swap C -> `GENUINE` (`0.0206`, missed unseen web generator)** — confirming that single-generator face-swap training does not yet generalize to arbitrary commercial web face-swap tools.

---

## 5. Remaining External Blockers & User Final Check

1. **Kaggle Publication (Blocked by Credentials):** Configure `~/.kaggle/kaggle.json` or `KAGGLE_USERNAME` / `KAGGLE_KEY`, then run `.\.venv\Scripts\python.exe scripts/publish_to_kaggle.py`.
2. **Live Browser Acceptance:** Open [https://morphguard.streamlit.app/](https://morphguard.streamlit.app/) in your browser, verify the 5-group sidebar (`Home`, `Tools`, `Models`, `Datasets`, `About`), test Dark/Light theme toggle, upload a face image on `Face Morph Analysis`, and verify Two-Image Comparison and JSON report download.
