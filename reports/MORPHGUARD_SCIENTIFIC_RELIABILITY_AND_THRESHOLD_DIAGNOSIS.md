# MorphGuard V3.2 — Scientific Reliability, Threshold & Calibration Diagnosis

**Model Analyzed:** `combined_svm` (`models/trained/combined_svm.joblib`, SHA-256 `edcdbb4bfe60077521b98bae792372f121d41f7abcbba40ac1d2b84089ea7a84`)  
**Canonical Threshold:** $\tau^* = 0.0051$  
**Canonical Held-Out Test Performance (n = 285):** Accuracy `96.49%`, APCER `0.0132`, BPCER `0.1228`, ACER `0.0680`, ROC-AUC `0.9878`

---

## 1. Root-Cause Diagnosis of Genuine False Positives

1. **Platt-Scaled Probability Compression & Class Ordering (`[0, 1]`):**
   - `combined_svm` is an `sklearn.pipeline.Pipeline(['standardscaler', 'svc'])` with `classes_ = [0, 1]` (`0 = genuine`, `1 = morphed`).
   - Positive-class probabilities `predict_proba(X)[:, 1]` are compressed into a narrow low range:
     - **Validation Genuine (n = 57):** `min = 0.000262`, `median = 0.001436`, `p90 = 0.014370`, `max = 0.033537`
     - **Validation Morphed (n = 264):** `min = 0.002264`, `median = 0.023738`, `p10 = 0.005607`, `max = 0.769152`
     - **Validation ROC-AUC:** `0.9144`
   - Because `SVC` Platt-scaled probabilities for morphs have a median of only `0.0237`, a standard `0.50` cutoff misses **92.05%** of morph attacks on validation (`APCER = 0.9205`).
2. **Why $\tau^* = 0.0051$ Was Selected & Its False-Positive Trade-off:**
   - Threshold $\tau^* = 0.0051$ was selected on the 321-sample validation split by minimizing $\text{ACER} = (\text{APCER} + \text{BPCER}) / 2$.
   - Even on **in-domain** validation genuine portraits, $\tau^* = 0.0051$ incurs a **21.05% BPCER** (genuine false-positive rate) because `p90 = 0.014370 > 0.0051`.
   - Consequently, an input can have a **negative raw SVM decision margin** (e.g. `-0.52` to `-0.61`) and `P(genuine) > 0.98`, yet still be classified `MORPHED` because `P(morph) = 0.011–0.019 >= 0.0051`.

---

## 2. Validation-Only Threshold Sensitivity Analysis (n = 321)

| Threshold ($\tau$) | Val Accuracy | Val APCER | Val BPCER (Genuine FPR) | Val ACER |
| :---: | :---: | :---: | :---: | :---: |
| **0.0051 (Canonical min-ACER)** | **0.9128** | **0.0606** | **0.2105** | **0.1356** |
| 0.0100 | 0.6449 | 0.4015 | 0.1404 | 0.2709 |
| 0.0200 | 0.5826 | 0.4924 | 0.0702 | 0.2813 |
| 0.0500 | 0.5078 | 0.5985 | 0.0000 | 0.2992 |
| 0.1000 | 0.3988 | 0.7311 | 0.0000 | 0.3655 |
| 0.2500 | 0.3396 | 0.8030 | 0.0000 | 0.4015 |
| 0.5000 | 0.2430 | 0.9205 | 0.0000 | 0.4602 |

*Raising $\tau$ to reduce genuine false positives immediately degrades morph detection (`APCER` rises from `6.06%` to `40.15%` at $\tau = 0.0100$).*

---

## 3. Controlled Degradation & Domain-Shift Experiment (15 Genuine Test Portraits)

| Condition | `GENUINE` | `MORPHED` (FP) | `FACE NOT DETECTED` | Median `P(morph)` |
| :--- | :---: | :---: | :---: | :---: |
| **Original (JPEG Q95)** | 13 | 1 | 1 | `0.0012` |
| **JPEG Compression (Q60)** | 13 | 1 | 1 | `0.0013` |
| **Resize `150×200` + JPEG Q60** | 9 | 3 | 3 | `0.0025` |
| **Gaussian Blur (`k=9`)** | 12 | 3 | 0 | `0.0017` |

- Downscaling to `150×200` with JPEG Q60 **more than doubled** median `P(morph)` (`0.0012` → `0.0025`) and tripled both genuine false positives (`1` → `3`) and face-detection failures (`1` → `3`).
- Gaussian blur (`k=9`) also tripled genuine false positives (`1` → `3`).

---

## 4. Independent Casual-Photo Dataset & Face-Swap Scope Limitations

- **No Independent Casual-Photo Dataset:** Only `MONOT` and `ONOT` are available locally. No independent, licensed, ground-truth-labeled casual smartphone/messaging portrait dataset is present to train or calibrate a cross-domain model without overfitting.
- **AI Face-Swapping Outside Scope:** Existing 21 models were trained exclusively on `MONOT`/`ONOT` morph detection. AI face-swapping is a distinct manipulation family requiring separate authorized datasets and independent evaluation.
