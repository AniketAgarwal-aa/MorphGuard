# MorphGuard V3.2 — Kaggle Models Packaging & Verification Report

**Document ID:** `MORPHGUARD-KAGGLE-VERIFICATION-V3.2`  
**Date:** November 23, 2026  
**Auditor:** Antigravity AI Assistant  
**Platform Target:** Kaggle Models (`kagglehub` / `kaggle` CLI)  
**Package Staging Directory:** `models/kaggle_export/`  
**Status:** **PACKAGE READY & VERIFIED LOCALLY · AUTHENTICATION REQUIRED FOR REMOTE PUBLISH**  

---

## 1. Executive Summary

In accordance with Section 1 and Phase 2-4 instructions, the complete package of **all 21 trained MorphGuard models** has been assembled, cryptographically verified, and configured for **Kaggle Models** hosting.

The official Kaggle publishing libraries (`kaggle` v1.7.4.5 and `kagglehub` v1.0.2) have been installed in the virtual environment. All 21 checkpoints were verified byte-for-byte against the authoritative local registry (`models/metadata/model_registry.json`).

Because no `kaggle.json` API token or environment credentials (`KAGGLE_USERNAME`, `KAGGLE_KEY`) are present on the local machine (`C:\Users\admin\.kaggle\kaggle.json` does not exist), the entire resource has been staged, verified, and accompanied by an automated publication script (`scripts/publish_to_kaggle.py`).

---

## 2. Packaged Model Inventory & Cryptographic Hashes (21 Models)

Every model was copied from its source path into `models/kaggle_export/` and verified with SHA-256:

| # | Model Identifier | Target Path in Package | Framework | Size (Bytes) | SHA-256 Checksum | Calibrated $\tau^*$ | Test Accuracy |
| :-: | :--- | :--- | :--- | :-: | :--- | :-: | :-: |
| 1 | `combined_svm` | `classical/combined_svm.joblib` | scikit-learn | 705,377 | `ba6e07b22a00c14b7ecb0c16999a0d84a75ea9c6a735c023d517173b98c36647` | **0.0051** | **96.49%** |
| 2 | `hog_svm` | `classical/hog_svm.joblib` | scikit-learn | 703,790 | `5996a6058fe84666d92ecf63567d165fe5a7ae2272e0a2d5eeb2761858a74ec3` | 0.0040 | 96.14% |
| 3 | `logistic_regression` | `classical/logistic_regression.joblib` | scikit-learn | 49,692 | `83ea91535eeb34dae1634b077a7feea300eb0e28d8b671a81498b846e9dfec69` | 0.0016 | 96.14% |
| 4 | `hist_gradient_boosting` | `classical/hist_gradient_boosting.joblib` | scikit-learn | 280,958 | `3690d796637e1a3848b78351b033d59e9a4f6be5992955f2694b8e210168b4ef` | 0.0006 | 96.14% |
| 5 | `extra_trees` | `classical/extra_trees.joblib` | scikit-learn | 1,770,229 | `6114eb384c177579c3cfc7ebefce81cc001396b27e8a93be9f52f36bc932a39a` | 0.2526 | 95.44% |
| 6 | `rf_combined` | `classical/rf_combined.joblib` | scikit-learn | 4,242,572 | `6cebe736b7b25e77c5c0401826cf9380df14419614a9a62a937a544c017bc7c9` | 0.2670 | 95.09% |
| 7 | `linear_svm` | `classical/linear_svm.joblib` | scikit-learn | 49,521 | `a6ca6cf7c7c5ff07844a42b1fe3ee5b306fc6e2aebfc345bb38ec02eb9aa9882` | 0.0010 | 95.09% |
| 8 | `efficientnet_b0` | `deep_learning/efficientnet_b0.pt` | PyTorch | 16,193,425 | `d5aa11a43a054452178d228f44ff530f295b9c7b952bba9fa8e788eb22a7f516` | **0.0032** | **91.58%** |
| 9 | `voting_ensemble` | `classical/voting_ensemble.joblib` | scikit-learn | 53,607 | `4fcd9ff8448eb520473950ef91494eaae2b090bf5258dbfe9ae97cff1a05ae13` | 0.1631 | 89.12% |
| 10 | `stacking_ensemble` | `classical/stacking_ensemble.joblib` | scikit-learn | 57,015 | `ba9c99ecf359cfa588ae16e5fbfa1e5d6d877e74fe0146e5ca93ca9fe8a14ec1` | 0.4435 | 88.07% |
| 11 | `custom_cnn` | `deep_learning/custom_cnn.pt` | PyTorch | 5,669,201 | `ebc92c97486e969a531e285d38a8e32c88426fc36ae330ff2dbd809ee85d9b23` | 0.5000 | 87.72% |
| 12 | `lbp_svm` | `classical/lbp_svm.joblib` | scikit-learn | 15,225 | `f5aeaf5c711a1415dfbdf5a1a3e6f982eb872958315ea05168e3b3c66f57077a` | 0.0917 | 82.46% |
| 13 | `mobilenet_v3_small` | `deep_learning/mobilenet_v3_small.pt`| PyTorch | 3,844,481 | `bf40523277cb700810408542fc7d620616b671607ecab37951a8f9fa4666f7f6` | 0.9318 | 80.00% |
| 14 | `lda` | `classical/lda.joblib` | scikit-learn | 1,847 | `e3bf730489cf308b2c2f1f54be6058b438317e0892c90e0c1f30a9ce02390a37` | 0.5580 | 76.49% |
| 15 | `resnet18` | `deep_learning/resnet18.pt` | PyTorch | 44,792,577 | `f0fb57fc558ff416df98dd56ff1c2057d413158c89b3fec22646c24385f7ea14` | 0.000007 | 71.23% |
| 16 | `densenet121` | `deep_learning/densenet121.pt` | PyTorch | 27,975,189 | `84c6646b9a896a297e6e584f3316bc8d1600c02be556d494921966ec719c8d5a` | 0.0060 | 63.86% |
| 17 | `resnet34` | `deep_learning/resnet34.pt` | PyTorch | 85,257,089 | `961f748ff7227bf053cfd1db55c2f0f46ffdbd8098c4749652c78161f365d9d7` | 0.3113 | 62.11% |
| 18 | `gaussian_nb` | `classical/gaussian_nb.joblib` | scikit-learn | 1,939 | `8a5c3639a5ab11a300a89d3d3ef0c78a01f5f3e4e94b155aa9142ec73f8480d1` | 0.3712 | 60.35% |
| 19 | `glcm_rf` | `classical/glcm_rf.joblib` | scikit-learn | 100,569 | `1cb5f3b79ba13271cc26019a71be7aa2b5a1b55c65664ae6c050a41764aa5cf4` | 0.4196 | 52.98% |
| 20 | `resnet50` | `deep_learning/resnet50.pt` | PyTorch | 94,103,425 | `f2fc8c679a9aa88aa97a44ce2f567084c8a514d84a753697eb3388a101f3f4c6` | 0.000703 | 48.77% |
| 21 | `knn` | `classical/knn.joblib` | scikit-learn | 41,507 | `b680727a858547ca28eb8309a47d2fbb55288be08a13cb94c7ca9df2b231ff65` | 0.5921 | 37.54% |

**Total Checkpoints:** 21 / 21  
**Total Package Payload:** ~280 MB  

---

## 3. Package File Structure

```
models/kaggle_export/
├── classical/                      # 14 Scikit-learn serialized estimators
│   ├── combined_svm.joblib
│   ├── hog_svm.joblib
│   └── ... (12 more)
├── deep_learning/                  # 7 PyTorch neural network checkpoints
│   ├── efficientnet_b0.pt
│   ├── custom_cnn.pt
│   └── ... (5 more)
├── metadata/                       # Model metadata and registry JSONs
│   ├── model_registry.json
│   ├── combined_svm.json
│   └── ... (20 more)
├── model-metadata.json             # Kaggle Model metadata
├── model-instance-metadata.json    # Kaggle Model Variation metadata
├── kaggle_package_manifest.json    # Cryptographic index with SHA-256 hashes
└── README.md                       # Comprehensive Kaggle model card
```

---

## 4. How the User Can Publish to Kaggle

Once the user returns, publishing to Kaggle requires two steps:

1. **Place Kaggle Token:**
   - Go to [https://www.kaggle.com/settings](https://www.kaggle.com/settings) -> click **"Create New Token"**.
   - Save the downloaded `kaggle.json` into:
     `C:\Users\admin\.kaggle\kaggle.json`
2. **Execute Automated Publication Script:**
   ```powershell
   cmd /c ".venv\Scripts\python.exe scripts/publish_to_kaggle.py"
   ```
   This script calls `kagglehub.model_upload()`, creating the model resource under your authenticated account and publishing all 21 models.
