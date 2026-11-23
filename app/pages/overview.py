from pathlib import Path
import json
import sys
import streamlit as st

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from app.components import (
    inject_css, page_header, metric_card,
    section_title, footer, get_accent_color, get_current_theme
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
        'learning architectures have been calibrated on independent validation data without subject identity leakage.'
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button('🚀 Launch Face Analysis', type='primary', use_container_width=True, key='hero_btn_analyze'):
            st.switch_page('pages/1_Face_Morph_Analysis.py')
    with c2:
        if st.button('📊 Model Benchmarks', use_container_width=True, key='hero_btn_bench'):
            st.switch_page('pages/2_Model_Comparison.py')
    with c3:
        if st.button('📁 Dataset Explorer', use_container_width=True, key='hero_btn_data'):
            st.switch_page('pages/4_Dataset_Explorer.py')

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

# ── Interactive Column-Based Category Navigation ─────────────────────────────
st.markdown('---')
section_title('Interactive Platform Navigation', 'Explore sections divided into functional columns. Click any option to open that module.')

if 'selected_section' not in st.session_state:
    st.session_state['selected_section'] = None

# Row 1: 3 Columns
row1_col1, row1_col2, row1_col3 = st.columns(3)

with row1_col1:
    st.markdown(
        f'''<div class="panel" style="min-height: 230px; border-top: 3px solid {get_accent_color()};">
          <div style="font-size:1.15rem; font-weight:750; margin-bottom: 0.4rem;">🔍 1. Analyze Face</div>
          <p style="font-size:0.86rem; opacity:0.85; line-height:1.5;">
            Upload facial photographs for single-image morph attack detection or dual-image comparison against enrolled bona fide captures.
          </p>
        </div>''',
        unsafe_allow_html=True
    )
    if st.button('Single-Image Morph Detection', use_container_width=True, key='card_nav_single'):
        st.switch_page('pages/1_Face_Morph_Analysis.py')
    if st.button('Dual-Image Morph Comparison', use_container_width=True, key='card_nav_dual'):
        st.switch_page('pages/1_Face_Morph_Analysis.py')

with row1_col2:
    st.markdown(
        f'''<div class="panel" style="min-height: 230px; border-top: 3px solid {get_accent_color()};">
          <div style="font-size:1.15rem; font-weight:750; margin-bottom: 0.4rem;">📊 2. Explore Models</div>
          <p style="font-size:0.86rem; opacity:0.85; line-height:1.5;">
            Evaluate 21 classical, ensemble, and deep neural network models with ROC curves, DET curves, and ISO/IEC 30107-3 metrics.
          </p>
        </div>''',
        unsafe_allow_html=True
    )
    if st.button('21-Model Comparative Benchmark', use_container_width=True, key='card_nav_benchmark'):
        st.switch_page('pages/2_Model_Comparison.py')
    if st.button('Model Explainability & Heatmaps', use_container_width=True, key='card_nav_explain'):
        st.switch_page('pages/3_Explainability.py')
    if st.button('Research Experiments & Ablations', use_container_width=True, key='card_nav_exp'):
        st.switch_page('pages/5_Research_Experiments.py')

with row1_col3:
    st.markdown(
        f'''<div class="panel" style="min-height: 230px; border-top: 3px solid {get_accent_color()};">
          <div style="font-size:1.15rem; font-weight:750; margin-bottom: 0.4rem;">⚙️ 3. Understand System</div>
          <p style="font-size:0.86rem; opacity:0.85; line-height:1.5;">
            Inspect the defensive preprocessing gate, multi-scale texture extraction (LBP, HOG, GLCM), and end-to-end inference flow.
          </p>
        </div>''',
        unsafe_allow_html=True
    )
    if st.button('System Architecture & Dataflow', use_container_width=True, key='card_nav_arch'):
        st.switch_page('pages/how_it_works.py')
    if st.button('Detection Methodology & Math', use_container_width=True, key='card_nav_method'):
        st.switch_page('pages/6_Methodology.py')
    if st.button('Technology & Feature Deep Dive', use_container_width=True, key='card_nav_tech'):
        st.switch_page('pages/models_technology.py')

st.markdown('<div style="height: 12px;"></div>', unsafe_allow_html=True)

# Row 2: 3 Columns
row2_col1, row2_col2, row2_col3 = st.columns(3)

with row2_col1:
    st.markdown(
        f'''<div class="panel" style="min-height: 230px; border-top: 3px solid {get_accent_color()};">
          <div style="font-size:1.15rem; font-weight:750; margin-bottom: 0.4rem;">🔬 4. Research & Evidence</div>
          <p style="font-size:0.86rem; opacity:0.85; line-height:1.5;">
            Explore the 46,792 biometric image corpus, review subject-disjoint partition graphs, and audit dataset governance.
          </p>
        </div>''',
        unsafe_allow_html=True
    )
    if st.button('Dataset Explorer & Distributions', use_container_width=True, key='card_nav_data_exp'):
        st.switch_page('pages/4_Dataset_Explorer.py')
    if st.button('Dataset Specifications & Governance', use_container_width=True, key='card_nav_gov'):
        st.switch_page('pages/datasets.py')

with row2_col2:
    st.markdown(
        f'''<div class="panel" style="min-height: 230px; border-top: 3px solid {get_accent_color()};">
          <div style="font-size:1.15rem; font-weight:750; margin-bottom: 0.4rem;">📚 5. Documentation</div>
          <p style="font-size:0.86rem; opacity:0.85; line-height:1.5;">
            Read comprehensive technical documentation, local reproduction instructions, and public model hub checkpoints.
          </p>
        </div>''',
        unsafe_allow_html=True
    )
    if st.button('Technical Documentation & API', use_container_width=True, key='card_nav_docs'):
        st.switch_page('pages/technical_documentation.py')
    c_gh, c_hf = st.columns(2)
    with c_gh:
        st.link_button('GitHub Source', 'https://github.com/AniketAgarwal-aa/MorphGuard', use_container_width=True)
    with c_hf:
        st.link_button('Hugging Face', 'https://huggingface.co/AniketAgarwal-aa/MorphGuard-Models', use_container_width=True)

with row2_col3:
    st.markdown(
        f'''<div class="panel" style="min-height: 230px; border-top: 3px solid {get_accent_color()};">
          <div style="font-size:1.15rem; font-weight:750; margin-bottom: 0.4rem;">ℹ️ 6. About MorphGuard</div>
          <p style="font-size:0.86rem; opacity:0.85; line-height:1.5;">
            Learn about project origins, intended use cases, scientific limitations, and responsible biometrics governance.
          </p>
        </div>''',
        unsafe_allow_html=True
    )
    if st.button('About Project & Mission', use_container_width=True, key='card_nav_about'):
        st.switch_page('pages/about.py')
    if st.button('Limitations, Privacy & GDPR', use_container_width=True, key='card_nav_limits'):
        st.switch_page('pages/7_Limitations_And_Info.py')

# ── End-to-End Processing Architecture Flowchart ──────────────────────────────
st.markdown('---')
section_title('End-to-End Morph Detection Architecture')
_is_dark = get_current_theme() == 'dark'
_p_bg = 'rgba(53,209,196,.12)' if _is_dark else 'rgba(2,132,199,.10)'
_p_bdr = '#2a7a6e' if _is_dark else '#0284c7'
_p_clr = '#35d1c4' if _is_dark else '#0284c7'
_arrow_clr = '#4a7488' if _is_dark else '#64748b'
_sub_clr = '#91a8ba' if _is_dark else '#64748b'

st.markdown(
    f'''
<div class="progress-card" style="text-align:center;padding:1.4rem 1rem">
  <div style="color:{_p_clr};font-size:.74rem;letter-spacing:.18em;margin-bottom:.8rem;font-weight:750">SCIENTIFIC DETECTION PIPELINE</div>
  <div style="display:flex;align-items:center;justify-content:center;gap:.6rem;flex-wrap:wrap">
    <div style="background:{_p_bg};border:1px solid {_p_bdr};border-radius:10px;padding:.5rem .95rem;color:{_p_clr};font-weight:700">📤 Image Ingestion</div>
    <div style="color:{_arrow_clr};font-size:1.3rem">→</div>
    <div style="background:{_p_bg};border:1px solid {_p_bdr};border-radius:10px;padding:.5rem .95rem;color:{_p_clr};font-weight:700">🔍 Face Localization & Align</div>
    <div style="color:{_arrow_clr};font-size:1.3rem">→</div>
    <div style="background:{_p_bg};border:1px solid {_p_bdr};border-radius:10px;padding:.5rem .95rem;color:{_p_clr};font-weight:700">🧬 Multi-Scale Texture (6,103D)</div>
    <div style="color:{_arrow_clr};font-size:1.3rem">→</div>
    <div style="background:{_p_bg};border:1px solid {_p_bdr};border-radius:10px;padding:.5rem .95rem;color:{_p_clr};font-weight:700">⚖️ Calibrated Threshold (τ*)</div>
    <div style="color:{_arrow_clr};font-size:1.3rem">→</div>
    <div style="background:{_p_bg};border:1px solid {_p_bdr};border-radius:10px;padding:.5rem .95rem;color:{_p_clr};font-weight:700">🛡️ Authoritative Binary Decision</div>
  </div>
  <div style="color:{_sub_clr};font-size:.82rem;margin-top:.85rem">
    Haar cascade · Blur/contrast quality scoring · Uniform LBP (10D) · HOG (6,084D) · GLCM Haralick (5D) · PyTorch Normalized Crops · Explanation generator
  </div>
</div>
''',
    unsafe_allow_html=True,
)

footer()
