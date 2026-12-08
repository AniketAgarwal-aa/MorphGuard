from pathlib import Path
import sys
import streamlit as st

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from app.components import (
    inject_css, page_header, section_title, footer, get_accent_color
)

inject_css()

page_header(
    'BIOMETRIC PRESENTATION ATTACK DETECTION',
    'MorphGuard Research Platform',
    'Facial morph attack detection using multi-scale texture descriptors and deep neural networks calibrated under ISO/IEC 30107-3.',
)

# ── Primary Call to Action ───────────────────────────────────────────────────
st.write(
    'Upload a facial portrait to run face localization, image quality checks, and morph attack detection '
    'across 21 calibrated classical, ensemble, and deep learning models.'
)
if st.button('Start Face Analysis', type='primary', key='hero_btn_analyze'):
    st.switch_page('pages/1_Face_Morph_Analysis.py')

# ── Four Primary Category Cards ──────────────────────────────────────────────
st.markdown('---')
section_title('Explore MorphGuard')

accent = get_accent_color()
col1, col2 = st.columns(2)

with col1:
    st.markdown(
        f'''<div class="panel" style="border-top: 3px solid {accent}; min-height: 145px;">
          <div style="font-size:1.1rem; font-weight:750; margin-bottom: 0.4rem;">🔍 Tools</div>
          <p style="font-size:0.88rem; opacity:0.85; line-height:1.5;">
            Single-image morph attack detection and side-by-side two-image comparison with quality advisories and JSON report exports.
          </p>
        </div>''',
        unsafe_allow_html=True
    )
    if st.button('Open Face Morph Analysis', use_container_width=True, key='card_tools_btn'):
        st.switch_page('pages/1_Face_Morph_Analysis.py')

    st.markdown('<div style="height: 12px;"></div>', unsafe_allow_html=True)

    st.markdown(
        f'''<div class="panel" style="border-top: 3px solid {accent}; min-height: 145px;">
          <div style="font-size:1.1rem; font-weight:750; margin-bottom: 0.4rem;">📁 Datasets</div>
          <p style="font-size:0.88rem; opacity:0.85; line-height:1.5;">
            Explore aggregate statistics across 46,792 MONOT and ONOT biometric records, identity-disjoint splits, and detection methodology.
          </p>
        </div>''',
        unsafe_allow_html=True
    )
    if st.button('Open Dataset Explorer', use_container_width=True, key='card_data_btn'):
        st.switch_page('pages/4_Dataset_Explorer.py')

with col2:
    st.markdown(
        f'''<div class="panel" style="border-top: 3px solid {accent}; min-height: 145px;">
          <div style="font-size:1.1rem; font-weight:750; margin-bottom: 0.4rem;">📊 Models</div>
          <p style="font-size:0.88rem; opacity:0.85; line-height:1.5;">
            Compare all 21 trained models on the 285-sample held-out test split with APCER, BPCER, ACER, ROC-AUC, and feature-space insights.
          </p>
        </div>''',
        unsafe_allow_html=True
    )
    if st.button('Open Model Benchmark', use_container_width=True, key='card_models_btn'):
        st.switch_page('pages/2_Model_Comparison.py')

    st.markdown('<div style="height: 12px;"></div>', unsafe_allow_html=True)

    st.markdown(
        f'''<div class="panel" style="border-top: 3px solid {accent}; min-height: 145px;">
          <div style="font-size:1.1rem; font-weight:750; margin-bottom: 0.4rem;">ℹ️ About</div>
          <p style="font-size:0.88rem; opacity:0.85; line-height:1.5;">
            Review project scope, the 7-stage processing architecture, domain-shift limitations, privacy safeguards, and public repositories.
          </p>
        </div>''',
        unsafe_allow_html=True
    )
    if st.button('Open About MorphGuard', use_container_width=True, key='card_about_btn'):
        st.switch_page('pages/about.py')

st.markdown('---')
st.caption('21 calibrated models (top: Combined SVM, 96.49% test accuracy, 0.0680 ACER) · 46,792 audited MONOT/ONOT records.')
c_gh, c_hf = st.columns(2)
with c_gh:
    st.link_button('GitHub Source Repository', 'https://github.com/AniketAgarwal-aa/MorphGuard', use_container_width=True)
with c_hf:
    st.link_button('Hugging Face Model Hub', 'https://huggingface.co/AniketAgarwal-aa/MorphGuard-Models', use_container_width=True)

footer()
