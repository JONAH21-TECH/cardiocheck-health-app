import streamlit as st


def go(page: str, clear_result: bool = False):
    """Callback for buttons: runs before widgets are drawn, so changing the page is allowed."""
    if clear_result:
        st.session_state.pop("result", None)
    st.session_state["nav"] = page
