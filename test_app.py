from pathlib import Path

from streamlit.testing.v1 import AppTest

MAIN = str(Path(__file__).resolve().parents[1] / "app" / "main.py")


def run():
    at = AppTest.from_file(MAIN, default_timeout=30)
    at.run()
    return at


def test_home_loads():
    at = run()
    assert not at.exception
    assert any("CardioCheck" in m.value for m in at.markdown)


def test_full_flow_to_results():
    at = run()
    at.session_state["nav"] = "Assessment"
    at.run()
    assert not at.exception
    for sb in at.selectbox:
        sb.select_index(0)
    at.button[0].click()  # Classify
    at.run()
    assert not at.exception
    assert at.session_state["nav"] == "Results"
    assert "result" in at.session_state


def test_incomplete_form_blocked():
    at = run()
    at.session_state["nav"] = "Assessment"
    at.run()
    at.button[0].click()
    at.run()
    assert at.session_state["nav"] == "Assessment"
    assert len(at.error) >= 4


def test_performance_page_loads():
    at = run()
    at.session_state["nav"] = "Model Performance"
    at.run()
    assert not at.exception


def test_results_without_data_shows_info():
    at = run()
    at.session_state["nav"] = "Results"
    at.run()
    assert not at.exception and len(at.info) == 1


def test_home_button_navigates():
    at = run()
    at.button[0].click()
    at.run()
    assert not at.exception
    assert at.session_state["nav"] == "Assessment"
