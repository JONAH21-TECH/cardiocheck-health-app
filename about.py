import streamlit as st

from app.core.config import APP_NAME
from app.ui.styles import disclaimer


def render():
    st.title(f"About {APP_NAME}")
    st.subheader("Background and objectives")
    st.write("This is an educational project that takes a hospital dataset through the full machine learning workflow: "
             "data inspection, preprocessing, model comparison, evaluation, export and a working application.")
    st.subheader("Workflow")
    st.markdown("Data → stratified split → preprocessing pipeline → five models compared → best model evaluated → exported with joblib → loaded by this app.")
    st.subheader("Technology")
    st.markdown("Python, Streamlit, Pandas, NumPy, Plotly, scikit-learn, Joblib and Pytest. One integrated app, no separate frontend or backend.")
    st.subheader("Privacy")
    st.write("Entries are kept only in your browser session while you use the app. Nothing is saved to a database or file.")
    st.subheader("Ethics and limitations")
    st.write("The dataset is synthetic and the model performs at chance level, so no output should be treated as medical information. "
             "Real clinical use would need validated data, clinical review and regulatory approval.")
    disclaimer()
