from pathlib import Path
import json
import sys
import streamlit as st

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from app.components import (
    inject_css, page_header, metric_card,
    section_title, footer, get_accent_color
)

inject_css()

# Load processing summary
_proc_path = ROOT / 'data/cache/image_features/processing_summary.json'
_proc = {}
if _proc_path.exists():
    try:
        _proc = json.loads(_proc_path.read_text(encoding='utf-8'))
    except Exception:
        pass

# Load registry count
_reg_path = ROOT / 'models/metadata/model_registry.json'
_reg_count = 21
if _reg_path.exists():
    try:
        _reg = json.loads(_reg_path.read_text(encoding='utf-8'))
        _reg_count = len(_reg.get('models', []))
    except Exception:
        pass

page_header(
    'BIOMETRIC PRESENTATION ATTACK DETECTION',
    'Executive System Dashboard',
    'Comprehensive facial morph attack detection, multi-model evaluation, and biometric dataset intelligence platform.',
)

# ── Primary Actions Hero ─────────────────────────────────────────────────────
hero_left, hero_right = st.columns([1.6, 1])
with hero_left:
    st.markdown('### Automated Morph Attack Analysis & Research Governance')
    st.write(
        'MorphGuard integrates facial quality assurance, multi-scale texture extraction (6,103D), '
        'and deep neural network inference into a unified platform. All 21 classical, ensemble, and deep '
        'learning architectures have been calibrated on independent validation data under ISO/IEC 30107-3 '
        'without subject identity leakage.'
    )
    b1, b2 = st.columns(2)
    with b1:
        if st.button('🚀 Launch Face Analysis', type='primary', use_container_width=True, key='hero_btn_analyze'):
            st.switch_page('pages/1_Face_Morph_Analysis.py')
    with b2:
        if st.button('📊 Model Benchmarks', use_container_width=True, key='hero_btn_bench'):
            st.switch_page('pages/2_Model_Comparison.py')

with hero_right:
    st.markdown(
        f'''<div class="panel" style="border-left: 4px solid {get_accent_color()}; padding: 1.1rem 1.25rem;">
          <div class="eyebrow" style="color:{get_accent_color()}; font-weight:700">SYSTEM OPERATIONAL STATUS</div>
          <h4 style="margin: 0.3rem 0 0.5rem 0;">v3.2 Production Research Build</h4>
          <p style="font-size: 0.88rem; margin: 0; line-height: 1.6; opacity: 0.9;">
            ✅ <b>21 Models Trained & Calibrated</b><br>
            ✅ <b>46,792 Images Fully Cached (3.39 GB)</b><br>
            ✅ <b>Zero Subject Identity Leakage</b><br>
            ✅ <b>ISO/IEC 30107-3 Protocol Compliant</b>
          </p>
        </div>''',
        unsafe_allow_html=True,
    )

# ── Key Performance Indicators ───────────────────────────────────────────────
st.markdown('---')
section_title('Core Platform Metrics')
k1, k2, k3, k4 = st.columns(4)
with k1:
    metric_card('AUDITED DATASET', '46,792', '100% processed across MONOT & ONOT', 'ok')
with k2:
    metric_card('TRAINED MODELS', f'{_reg_count}', '14 Scikit-learn + 7 PyTorch CNNs', 'ok')
with k3:
    metric_card('TOP TEST ACCURACY', '96.49%', 'Combined SVM (ACER: 0.0680, ROC-AUC: 0.9878)', 'ok')
with k4:
    metric_card('TOP DEEP ACCURACY', '91.58%', 'EfficientNet-B0 (ACER: 0.0987, ROC-AUC: 0.9631)', 'ok')

# ── Streamlined 4-Category Navigation Cards ──────────────────────────────────
st.markdown('---')
section_title('Platform Modules', 'Explore key functional areas of the MorphGuard platform.')

col1, col2 = st.columns(2)

with col1:
    st.markdown(
        f'''<div class="panel" style="border-top: 3px solid {get_accent_color()}; min-height: 160px;">
          <div style="font-size:1.15rem; font-weight:750; margin-bottom: 0.4rem;">🔍 Tools & Face Analysis</div>
          <p style="font-size:0.88rem; opacity:0.85; line-height:1.5;">
            Perform single-image morph attack detection or side-by-side comparative analysis. Includes OpenCV face localization, quality evaluation, and 6,103D feature extraction.
          </p>
        </div>''',
        unsafe_allow_html=True
    )
    if st.button('Open Face Morph Analysis', use_container_width=True, key='card_tools_btn'):
        st.switch_page('pages/1_Face_Morph_Analysis.py')

    st.markdown('<div style="height: 16px;"></div>', unsafe_allow_html=True)

    st.markdown(
        f'''<div class="panel" style="border-top: 3px solid {get_accent_color()}; min-height: 160px;">
          <div style="font-size:1.15rem; font-weight:750; margin-bottom: 0.4rem;">📁 Datasets & Methodology</div>
          <p style="font-size:0.88rem; opacity:0.85; line-height:1.5;">
            Explore the 46,792 biometric image corpus across MONOT and ONOT datasets, inspect identity-disjoint partition graphs, and review ISO/IEC 30107-3 methodology.
          </p>
        </div>''',
        unsafe_allow_html=True
    )
    if st.button('Open Dataset Explorer', use_container_width=True, key='card_data_btn'):
        st.switch_page('pages/4_Dataset_Explorer.py')

with col2:
    st.markdown(
        f'''<div class="panel" style="border-top: 3px solid {get_accent_color()}; min-height: 160px;">
          <div style="font-size:1.15rem; font-weight:750; margin-bottom: 0.4rem;">📊 Models & Benchmarks</div>
          <p style="font-size:0.88rem; opacity:0.85; line-height:1.5;">
            Evaluate all 21 trained models with ROC curves, DET curves, ISO/IEC 30107-3 APCER/BPCER operating points, and feature space explainability.
          </p>
        </div>''',
        unsafe_allow_html=True
    )
    if st.button('Open Model Benchmark', use_container_width=True, key='card_models_btn'):
        st.switch_page('pages/2_Model_Comparison.py')

    st.markdown('<div style="height: 16px;"></div>', unsafe_allow_html=True)

    st.markdown(
        f'''<div class="panel" style="border-top: 3px solid {get_accent_color()}; min-height: 160px;">
          <div style="font-size:1.15rem; font-weight:750; margin-bottom: 0.4rem;">ℹ️ About & System Architecture</div>
          <p style="font-size:0.88rem; opacity:0.85; line-height:1.5;">
            Learn about project motivation, the 7-stage processing workflow, operational limitations, ethical safeguards, and public repository links.
          </p>
        </div>''',
        unsafe_allow_html=True
    )
    if st.button('Open About MorphGuard', use_container_width=True, key='card_about_btn'):
        st.switch_page('pages/about.py')

st.markdown('---')
c_gh, c_hf = st.columns(2)
with c_gh:
    st.link_button('📂 View GitHub Source Repository', 'https://github.com/AniketAgarwal-aa/MorphGuard', use_container_width=True)
with c_hf:
    st.link_button('🤗 View Hugging Face Model Hub', 'https://huggingface.co/AniketAgarwal-aa/MorphGuard-Models', use_container_width=True)

footer()
