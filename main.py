import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from app.core.config import APP_NAME
from app.ui.styles import apply_styles
from app.views import about, assessment, home, performance, results

st.set_page_config(page_title=APP_NAME, page_icon="🫀", layout="centered", initial_sidebar_state="collapsed")
apply_styles()

PAGES = {"Home": home, "Assessment": assessment, "Results": results, "Model Performance": performance, "About": about}
st.session_state.setdefault("nav", "Home")
st.sidebar.title(APP_NAME)
choice = st.sidebar.radio("Navigate", list(PAGES), key="nav")
PAGES[choice].render()
