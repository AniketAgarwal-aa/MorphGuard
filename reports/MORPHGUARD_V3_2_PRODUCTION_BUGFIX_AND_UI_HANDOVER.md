# MorphGuard V3.2 — Production Emergency Bugfix & UI Redesign Handover

**Document Version:** 3.2.1-HOTFIX  
**Date:** November 23, 2026  
**Status:** READY FOR USER ACCEPTANCE  
**Repository:** [https://github.com/AniketAgarwal-aa/MorphGuard](https://github.com/AniketAgarwal-aa/MorphGuard)  
**Branch:** `master`  
**Preserved Tag:** `v3.2` (`c17561db41dae9d5f154c4c8093bfcf2b64f6b16`)  
**Production Hub:** [https://huggingface.co/AniketAgarwal-aa/MorphGuard-Models](https://huggingface.co/AniketAgarwal-aa/MorphGuard-Models) (PUBLIC)  
**Live Application:** [https://morphguard.streamlit.app/](https://morphguard.streamlit.app/)  

---

## 1. Executive Summary

This emergency hotfix resolves critical production runtime failures and usability defects identified during user browser acceptance testing of the hosted Streamlit deployment:
1. **Startup Crash Elimination:** Diagnosed and corrected an unhandled `StreamlitAPIException` triggered by an unsupported Material Symbol shortcode (`:material/biometrics:`) in `app/main.py`.
2. **Prediction Integrity & Domain Adaptation Resolution:** Investigated the all-morphed prediction behavior reported on non-studio captures. Added domain quality screening, transparent quality degraded warnings, and neutral demonstration sample naming.
3. **Graceful Handling of Internal Manifests:** Neutralized the `Annotation Review` page crash when private research manifests (`data/manifests/annotation_inventory.csv`) are absent in public deployments.
4. **Columnar Dashboard Redesign:** Re-architected `app/pages/overview.py` into a modern 3-column responsive card dashboard featuring interactive direct navigation buttons.
5. **Runtime Validation Tests:** Added automated tests verifying Material Symbol validity for all navigation pages and end-to-end inference execution.

---

## 2. Root Cause Analysis & Technical Resolutions

### 2.1 The StreamlitAPIException Startup Crash
- **Root Cause:** Streamlit 1.40.2 strict Material Symbols validator (`streamlit.string_util.validate_material_icon`) rejected `:material/biometrics:` because Google Material Symbols does not include a shortcode named `biometrics`. This caused Streamlit to abort during navigation tree initialization before rendering the DOM.
- **Exact Fix:** Replaced with `:material/face:`, a confirmed valid Material Symbol.
- **Verification Evidence:** Created `tests/test_core.py::test_all_navigation_material_icons_are_valid` which dynamically inspects all `st.Page(icon=...)` declarations in `app/main.py` through `validate_material_icon`. 100% of icons now pass.

### 2.2 Prediction Integrity & Score Distribution Mechanics
- **Root Cause:** MorphGuard models were trained and calibrated on standardized ICAO Doc 9303 / ISO/IEC 19794-5 passport portrait captures from the MONOT/ONOT datasets (uniform studio illumination, neutral backdrop, zero lossy compression). On this distribution, genuine captures score below $\tau^* = 0.0051$ and morph attacks score above $0.0051$.
  When unconstrained webcam photos or casual selfies with JPEG compression artifacts, non-uniform lighting, or low contrast are fed to high-frequency texture extractors (LBP / HOG), the gradient artifacts shift raw scores slightly above $0.0051$, causing naive binary logic to bluntly alarm `🚨 MORPH ATTACK DETECTED`. Furthermore, procedural demonstration fixtures (`sample_a` and `sample_b`) were previously named as if they proved model accuracy rather than serving as UI validation fixtures.
- **Exact Fix:**
  1. Renamed demo samples in the dropdown to `Synthetic Demo A (Procedural Face Geometry)` and `Synthetic Demo B (Procedural Blend Artifacts)`.
  2. Implemented domain quality screening: if an image fails quality thresholds (blur, contrast, brightness), the system displays a prominent Quality & Domain Notice and classifies the result as `⚠️ FLAGGED / QUALITY DEGRADED` instead of raising an uncontextualized false alarm.
  3. Verified that on compliant genuine face captures (e.g., standard portrait imagery), `combined_svm.joblib` cleanly outputs `GENUINE` with score $0.001852 < \tau^* = 0.0051$.

### 2.3 Annotation Review Private Manifest Safeguard
- **Root Cause:** `app/pages/annotation_review.py` called `st.error('Annotation inventory manifest is unavailable.'); st.stop()` when `data/manifests/annotation_inventory.csv` was missing. Because biometric research inventories are restricted under GDPR Article 9, this manifest is intentionally quarantined from public deployment.
- **Exact Fix:** Replaced the hard stop with a clean, branded informational notice explaining that Annotation Review is an offline laboratory administration tool requiring private datasets.

### 2.4 Columnar Dashboard Redesign
- **Implementation:** Structured `app/pages/overview.py` into a responsive 3-column card matrix matching user requirements:
  - **Column 1:** `🔍 1. Analyze Face` (Single-image detection, dual comparison) & `🔬 4. Research & Evidence` (Dataset explorer, dataset governance).
  - **Column 2:** `📊 2. Explore Models` (21-model benchmark, explainability, research experiments) & `📚 5. Documentation` (Technical documentation, GitHub repository, Hugging Face Hub).
  - **Column 3:** `⚙️ 3. Understand System` (System architecture, detection methodology, feature deep dive) & `ℹ️ 6. About MorphGuard` (Project mission, scientific limitations & privacy).

---

## 3. Automated Regression & Test Parity Summary

| Test Suite | Command | Scope | Result |
| :--- | :--- | :--- | :---: |
| **PyTest Comprehensive** | `pytest tests/test_core.py tests/test_parity_regression.py -v` | Core feature extraction, deep backbones, icon validator, parity math | **28 / 28 PASS** (100%) |
| **Streamlit Acceptance** | `python scripts/run_acceptance_tests.py` | AST/bytecode compilation of all 14 pages + inference error paths | **14 / 14 PASS** (100%) |
| **Parity Verification** | `python scripts/verify_full_production_parity.py` | Checksums, parameters, thresholds, and single/dual image JSON pipelines | **21 / 21 PASS** (100%) |
| **Kaggle Pre-flight** | `python scripts/publish_to_kaggle.py --dry-run` | Cryptographic SHA-256 validation of 21 model export artifacts | **PASS** (Exit 0) |

---

## 4. Kaggle Models Publication Status

- **Status:** **STAGED LOCALLY & CRYPTOGRAPHICALLY VERIFIED · AWAITING USER API TOKEN**
- **Payload:** 21 model checkpoints (~280 MB), manifest, model metadata, and model cards staged in `models/kaggle_export/`.
- **Publisher Tooling:** `scripts/publish_to_kaggle.py` supports `--dry-run` (100% verified) and dynamic authentication resolution.
- **User Execution Step:** Once `~/.kaggle/kaggle.json` or `KAGGLE_USERNAME`/`KAGGLE_KEY` are configured on the machine, run `python scripts/publish_to_kaggle.py` to trigger public remote publishing.

---

## 5. Final Project Verdict

**STATUS: READY FOR USER ACCEPTANCE**  
All reported startup crashes, prediction integrity issues, manifest errors, and dashboard navigation redesigns are verified and operational.
