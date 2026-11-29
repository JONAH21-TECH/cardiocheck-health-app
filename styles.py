import streamlit as st

CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 880px;}
h1, h2, h3 {color: #0B4F6C; letter-spacing: -0.01em;}
.cc-hero {background: #0B4F6C; color: #fff; border-radius: 14px; padding: 1.6rem 1.4rem; margin-bottom: 1.2rem;}
.cc-hero h1 {color: #fff; margin: 0 0 .4rem 0; font-size: 2rem;}
.cc-hero p {color: #CFE6EF; margin: 0; font-size: 1.05rem;}
.cc-card {background: #EAF2F5; border-radius: 12px; padding: 1rem 1.1rem; margin-bottom: .8rem;}
.cc-result {border-radius: 12px; padding: 1.2rem; background: #EAF2F5; border: 2px solid #0B4F6C; margin-bottom: 1rem;}
.cc-result .label {font-size: 1.5rem; font-weight: 700; color: #0B4F6C;}
.cc-warn {background: #FDEEE8; border-radius: 12px; padding: .9rem 1.1rem; color: #7A2A12; margin-bottom: 1rem;}
.cc-small {color: #5A6F78; font-size: .9rem;}
</style>
"""


def apply_styles():
    st.markdown(CSS, unsafe_allow_html=True)


def disclaimer():
    from app.core.config import DISCLAIMER
    st.caption(DISCLAIMER)
