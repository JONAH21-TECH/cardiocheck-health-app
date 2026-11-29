import streamlit as st

from app.core.config import APP_NAME
from app.core.navigation import go
from app.ui.styles import disclaimer


def render():
    st.markdown(f"""<div class="cc-hero"><h1>{APP_NAME}</h1>
<p>Enter a few health measurements and see how a trained machine learning model classifies them.</p></div>""",
                unsafe_allow_html=True)
    st.button("Start an assessment", type="primary", use_container_width=True, key="home_cta",
              on_click=go, args=("Assessment",))
    st.subheader("How it works")
    st.markdown("""
1. **Enter** ten measurements: age, sex, blood pressure, cholesterol, BMI, smoking, diabetes, activity, stress and family history.
2. **The model** processes them with the same preprocessing used in training, then predicts a class.
3. **You see** the predicted class, the model's class probabilities and how well the model performed in testing.
""")
    st.subheader("What it can and cannot do")
    st.markdown("""
- It shows how a classification system works from data entry to result.
- It reports the model's real test performance on the Model Performance page, including its limits.
- It is **not** a diagnosis, and its output must not guide any health decision.
""")
    disclaimer()
