import pandas as pd
import plotly.express as px
import streamlit as st

from app.core.config import FIELDS
from app.core.navigation import go
from app.services import model_service as ms
from app.ui.styles import disclaimer


def render():
    st.title("Assessment result")
    result = st.session_state.get("result")
    if not result:
        st.info("No assessment yet. Complete the health assessment to see a result.")
        st.button("Go to assessment", type="primary", on_click=go, args=("Assessment",))
        return
    metrics = ms.load_metrics()
    st.markdown(f"""<div class="cc-result"><div class="cc-small">Predicted class</div>
<div class="label">{result['label']}</div></div>""", unsafe_allow_html=True)
    st.markdown(f"""<div class="cc-warn"><b>Read this first.</b> On held-out test data this model reached
{metrics['accuracy']:.1%} accuracy, while always guessing the more common class would reach
{metrics['majority_baseline_accuracy']:.1%}. Its predictions are no better than chance and must not be relied on.</div>""",
                unsafe_allow_html=True)
    for warning in result["warnings"]:
        st.warning(warning)
    probs = pd.DataFrame({"Class": list(result["probabilities"]), "Probability": list(result["probabilities"].values())})
    fig = px.bar(probs, x="Probability", y="Class", orientation="h", range_x=[0, 1], text_auto=".0%",
                 color_discrete_sequence=["#0B4F6C"])
    fig.update_layout(height=220, margin=dict(l=0, r=0, t=10, b=0), yaxis_title=None, xaxis_tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Class probabilities come from the model and are not clinical risk estimates.")
    st.subheader("Submitted information")
    table = pd.DataFrame({"Field": [FIELDS[n]["label"] for n in FIELDS],
                          "Value": [str(result["inputs"][n]) for n in FIELDS]})
    st.dataframe(table, hide_index=True, use_container_width=True)
    st.button("Start another assessment", type="primary", use_container_width=True,
              on_click=go, args=("Assessment", True))
    disclaimer()
