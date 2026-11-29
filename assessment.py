import streamlit as st

from app.core.config import FIELDS, GROUP_ORDER
from app.services import model_service as ms


def _widget(name, spec):
    key = f"in_{name}"
    if spec["kind"] == "choice":
        return st.selectbox(spec["label"], ms.choice_options(name), index=None,
                            placeholder="Select an option", help=spec["help"], key=key)
    if spec["kind"] == "int":
        return st.number_input(spec["label"], min_value=spec["min"], max_value=spec["max"],
                               value=spec["default"], step=1, help=spec["help"], key=key)
    return st.number_input(spec["label"], min_value=spec["min"], max_value=spec["max"],
                           value=spec["default"], step=0.1, format="%.1f", help=spec["help"], key=key)


def _submit():
    values = {n: st.session_state.get(f"in_{n}") for n in FIELDS}
    errors, warnings = ms.validate_inputs(values)
    st.session_state["form_errors"] = errors
    if errors:
        return
    try:
        result = ms.predict_health(values)
    except Exception as exc:  # shown to the user, never silently swallowed
        st.session_state["form_errors"] = [f"Prediction failed: {exc}"]
        return
    st.session_state["result"] = {"inputs": values, "warnings": warnings, **result}
    st.session_state["nav"] = "Results"


def _reset():
    for name in FIELDS:
        st.session_state.pop(f"in_{name}", None)
    st.session_state["form_errors"] = []
    st.session_state.pop("result", None)


def render():
    st.title("Health assessment")
    st.write("Fill in every field. Ranges the model was trained on are shown as guidance, not medical limits.")
    try:
        ms.load_model()
    except Exception:
        st.error("The trained model is not available. Place health_model.joblib in the models folder.")
        return
    with st.form("assessment_form"):
        for group in GROUP_ORDER:
            st.subheader(group)
            cols = st.columns(2)
            names = [n for n, s in FIELDS.items() if s["group"] == group]
            for i, name in enumerate(names):
                with cols[i % 2]:
                    _widget(name, FIELDS[name])
        for message in st.session_state.get("form_errors", []):
            st.error(message)
        left, right = st.columns(2)
        left.form_submit_button("Classify", type="primary", use_container_width=True, on_click=_submit)
        right.form_submit_button("Reset", use_container_width=True, on_click=_reset)
