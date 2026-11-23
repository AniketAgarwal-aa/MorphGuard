from pathlib import Path
import sys
import streamlit as st

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))

from morphguard.runtime import configure_logging
from app.components import inject_css, render_sidebar_controls

configure_logging()
st.set_page_config(
    page_title='MorphGuard — Biometric Facial Morph Attack Detection',
    page_icon='🛡️',
    layout='wide',
    initial_sidebar_state='expanded'
)

# Initialize theme state if not present
if 'theme' not in st.session_state:
    st.session_state['theme'] = 'dark'

inject_css()

# Render persistent sidebar controls (Branding, Version, Theme Toggle, Status)
render_sidebar_controls()

# ── Polished, streamlined navigation structured into 5 logical groups ────────
home_group = [
    st.Page('pages/overview.py', title='Executive Dashboard', icon='🏠'),
]

tools_group = [
    st.Page('pages/1_Face_Morph_Analysis.py', title='Face Morph Analysis', icon='🔍'),
]

models_group = [
    st.Page('pages/2_Model_Comparison.py', title='Model Benchmark', icon='📊'),
    st.Page('pages/3_Explainability.py', title='Model Insights', icon='🔬'),
]

datasets_group = [
    st.Page('pages/4_Dataset_Explorer.py', title='Dataset Explorer', icon='📁'),
    st.Page('pages/6_Methodology.py', title='Detection Methodology', icon='📐'),
]

about_group = [
    st.Page('pages/about.py', title='About MorphGuard', icon='ℹ️'),
    st.Page('pages/how_it_works.py', title='System Architecture', icon='⚙️'),
    st.Page('pages/7_Limitations_And_Info.py', title='Limitations & Privacy', icon='🛡️'),
]

navigation = st.navigation(
    {
        'Home': home_group,
        'Tools': tools_group,
        'Models': models_group,
        'Datasets': datasets_group,
        'About': about_group,
    },
    position='sidebar',
    expanded=True
)

navigation.run()
