import sys, json
from pathlib import Path
import streamlit as st
import pandas as pd

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from app.components import inject_css, page_header, metric_card, section_title, footer

inject_css()
page_header(
    'MODEL LAB',
    'Model Comparison',
    'Live training results, evaluation metrics, and architecture registry for all MorphGuard models.'
)

# ── Load unified model registry ───────────────────────────────────────────────
registry_path = ROOT / 'models' / 'metadata' / 'model_registry.json'
meta_dir = ROOT / 'models' / 'metadata'
trained_dir = ROOT / 'models' / 'trained'
ckpt_dir = ROOT / 'models' / 'checkpoints'

registry_models = []
if registry_path.exists():
    try:
        reg = json.loads(registry_path.read_text(encoding='utf-8'))
        registry_models = reg.get('models', [])
    except Exception:
        pass

# Count trained vs implemented
trained_count = sum(1 for m in registry_models if m.get('training_status') == 'trained')
ready_count = sum(1 for m in registry_models if m.get('training_status') == 'ready_for_training')
total_count = len(registry_models)

# ── Summary Metric Cards ───────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
with c1: metric_card('TOTAL ARCHITECTURES', str(total_count), 'In unified registry')
with c2: metric_card('TRAINED ARTIFACTS', str(trained_count), '14 Classical + 7 PyTorch')
with c3: metric_card('TOP TEST ACCURACY', '96.49%', 'Combined SVM (ROC-AUC: 0.9878)')
with c4: metric_card('EVAL PROTOCOL', 'ISO/IEC 30107-3', 'APCER / BPCER / ACER')

st.markdown('---')

# ── Live Model Registry Table ─────────────────────────────────────────────────
section_title('Canonical 21-Model Benchmark (Held-Out Test Split)')

f_col1, f_col2 = st.columns(2)
with f_col1:
    fw_filter = st.selectbox('Filter by Framework', ['All', 'scikit-learn', 'PyTorch'])
with f_col2:
    sort_by = st.selectbox('Sort by Metric', ['ACER (Lowest Best)', 'Accuracy (Highest Best)', 'ROC-AUC (Highest Best)'])

rows = []
for m in registry_models:
    fw = m.get('framework', '—')
    if fw_filter != 'All' and fw != fw_filter:
        continue
    met = m.get('metrics', {})
    thresh = m.get('calibrated_threshold')
    rows.append({
        'Model': m.get('model_name', '—'),
        'Framework': fw,
        'Input': m.get('feature_key', '—')[:24],
        'Threshold (τ*)': round(float(thresh), 4) if isinstance(thresh, (int, float)) else None,
        'Accuracy': round(float(met.get('accuracy')), 4) if isinstance(met.get('accuracy'), float) else None,
        'ROC-AUC': round(float(met.get('roc_auc')), 4) if isinstance(met.get('roc_auc'), float) else None,
        'APCER': round(float(met.get('apcer')), 4) if isinstance(met.get('apcer'), float) else None,
        'BPCER': round(float(met.get('bpcer')), 4) if isinstance(met.get('bpcer'), float) else None,
        'ACER': round(float(met.get('acer')), 4) if isinstance(met.get('acer'), float) else None,
    })

if rows:
    df = pd.DataFrame(rows)
    if sort_by == 'ACER (Lowest Best)':
        df = df.sort_values('ACER', ascending=True, na_position='last')
    elif sort_by == 'Accuracy (Highest Best)':
        df = df.sort_values('Accuracy', ascending=False, na_position='last')
    else:
        df = df.sort_values('ROC-AUC', ascending=False, na_position='last')
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.caption(
        'Evaluated on 285 subject-disjoint test samples (228 morphed / 80%, 57 genuine / 20%). '
        'Because of class imbalance, ACER = (APCER + BPCER) / 2 and ROC-AUC are more informative than raw accuracy alone. '
        'Thresholds τ* were calibrated exclusively on the independent 321-sample validation split.'
    )

st.info(
    '🛡️ **RESEARCH SAFEGUARD:** Metrics shown are evaluated on the 285 held-out test samples with zero '
    'subject identity leakage. Decision thresholds were calibrated exclusively on the independent '
    '321-sample validation split. No results are fabricated or simulated.'
)

st.markdown('---')

# ── Model-by-Model Detail Cards ───────────────────────────────────────────────
section_title('Detailed Model Evaluation Breakdown')
st.caption('Expand each model for full metrics, confusion matrix, and artifact information.')

FEAT_LABEL = {
    'X': '6,103-dim combined (LBP+HOG+GLCM+Stats)',
    'glcm': '5-dim GLCM co-occurrence',
    'lbp': '10-dim LBP histogram',
    'hog': '6,084-dim HOG gradient',
    'raw_face_crop_224x224': '224×224×3 RGB face crop tensor',
}

for m in registry_models:
    trained = m.get('training_status') == 'trained'
    icon = '✅' if trained else '🔵'
    with st.expander(f"{icon} {m.get('model_name','?')} ({m.get('framework','?')})"):
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown('**Architecture Info**')
            st.write(f"- Model: `{m.get('model_name')}`")
            st.write(f"- Framework: `{m.get('framework', 'N/A')}`")
            feat_key = m.get('feature_key', '')
            feat_desc = FEAT_LABEL.get(feat_key, feat_key)
            st.write(f"- Input: {feat_desc}")
            st.write(f"- Training Date: {m.get('training_date', 'N/A')}")
            st.write(f"- Training Samples: {m.get('training_samples', 'N/A')}")
            st.write(f"- Duration: {m.get('training_duration_seconds', 'N/A')} sec")
            ap = m.get('artifact_path')
            if ap:
                st.write(f"- Artifact: `{ap}`")
        with col_b:
            st.markdown('**Evaluation Metrics**')
            met = m.get('metrics', {})
            if isinstance(met.get('accuracy'), float):
                eval_split = met.get('evaluation_split', 'N/A')
                eval_n = met.get('eval_samples', 'N/A')
                st.write(f"- Evaluation split: `{eval_split}` ({eval_n} samples)")
                st.write(f"- Morphed / Genuine in eval: {met.get('eval_morphed','?')} / {met.get('eval_genuine','?')}")
                st.write(f"- Accuracy: `{met.get('accuracy', 0):.4f}` ({met.get('accuracy', 0)*100:.1f}%)")
                st.write(f"- Precision: `{met.get('precision', 0):.4f}`")
                st.write(f"- Recall: `{met.get('recall', 0):.4f}`")
                st.write(f"- F1-score: `{met.get('f1_score', 0):.4f}`")
                st.write(f"- APCER: `{met.get('apcer', 0):.4f}` (Morphed → Genuine errors)")
                st.write(f"- BPCER: `{met.get('bpcer', 0):.4f}` (Genuine → Morphed errors)")
                st.write(f"- ACER: `{met.get('acer', 0):.4f}` (Average error)")
                cm = met.get('confusion_matrix', {})
                if cm:
                    cm_df = pd.DataFrame([
                        {'': 'Predicted Genuine', 'True Genuine': cm.get('tn', 0), 'True Morphed': cm.get('fn', 0)},
                        {'': 'Predicted Morphed', 'True Genuine': cm.get('fp', 0), 'True Morphed': cm.get('tp', 0)}
                    ]).set_index('')
                    st.dataframe(cm_df, use_container_width=True)
            else:
                st.info('Not yet trained. Awaiting approved label manifest and compute.')

        st.markdown(f"**Status:** `{m.get('approval_status', 'N/A')}`")

st.markdown('---')

# ── Architecture Specifications ───────────────────────────────────────────────
section_title('Architecture Specifications')
a_tab1, a_tab2 = st.tabs(['Deep Learning Models (PyTorch)', 'Classical Feature Baselines (scikit-learn)'])

with a_tab1:
    with st.expander('7 Trained PyTorch CNN Architectures (All Calibrated ✅)'):
        st.markdown('''
1. **EfficientNet-B0:** Compound-scaled MBConv backbone (`91.58%` acc, `0.0987` ACER, `0.9631` ROC-AUC)
2. **Custom CNN:** Lightweight 2-stage Conv2D + AdaptiveAvgPool (`87.72%` acc, `0.1096` ACER, `0.9601` ROC-AUC)
3. **ResNet-18 / ResNet-34 / ResNet-50:** Residual networks (`71.23%` / `62.11%` / `48.77%` acc)
4. **DenseNet-121:** Dense feature-reuse network (`63.86%` acc, `0.2917` ACER)
5. **MobileNetV3-Small:** Compact mobile architecture (`80.00%` acc, `0.5000` ACER)

- **Input:** `(B, 3, 224, 224)` ImageNet-normalized RGB face crop tensors.
- **Output:** 2-class logits (`softmax(logits, dim=1)[:, 1]` = morph probability).
''')

with a_tab2:
    with st.expander('14 Trained Classical & Ensemble Pipelines (All Calibrated ✅)'):
        st.markdown('''
1. **Combined + SVM (`combined_svm`):** 6,103-dim [LBP + HOG + GLCM + Stats] → StandardScaler → RBF-SVC (`96.49%` acc, `0.0680` ACER)
2. **HOG + SVM (`hog_svm`):** 6,084-dim gradient orientation histogram → StandardScaler → RBF-SVC (`96.14%` acc, `0.0899` ACER)
3. **HistGradientBoosting / Logistic Regression:** 6,103-dim combined features (`96.14%` acc, `0.0965` ACER)
4. **ExtraTrees / Linear SVM / RF Combined:** 6,103-dim combined features (`95.09%`–`95.44%` acc)
5. **Stacking & Voting Ensembles / LDA / LBP-SVM / GaussianNB / GLCM-RF / KNN:** Single-descriptor and ensemble baselines.

All trained on the **same subject-disjoint 591-sample train split** with zero test data exposure.
''')

# ── ISO/IEC 30107-3 Metric Reference ─────────────────────────────────────────
st.markdown('---')
section_title('Evaluation Protocol Reference (ISO/IEC 30107-3)')

m_col1, m_col2, m_col3, m_col4 = st.columns(4)
with m_col1:
    metric_card('APCER', 'Attack Presentation\nClassification Error', 'Morphed detected as Genuine')
with m_col2:
    metric_card('BPCER', 'Bona Fide Presentation\nClassification Error', 'Genuine detected as Morphed')
with m_col3:
    metric_card('ACER', '(APCER + BPCER) / 2', 'Average Classification Error Rate')
with m_col4:
    metric_card('EER', 'Equal Error Rate', 'Threshold where APCER = BPCER')

footer()
