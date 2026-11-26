from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_single_prediction_and_blank_input():
    app = AppTest.from_file(APP, default_timeout=20).run()
    assert not app.exception
    app.button[0].click().run()
    assert app.warning
    app.text_area[0].set_value("The teacher is helpful and excellent.")
    app.button[0].click().run()
    assert not app.exception
    assert "Positive" in app.metric[0].value
    app.text_area[0].set_value("the teacher was a delight when he was explaining the modules")
    app.button[0].click().run()
    assert not app.exception
    assert "Positive" in app.metric[0].value


def test_all_workspace_pages_render():
    app = AppTest.from_file(APP, default_timeout=20).run()
    for page in ["Batch insights", "Model evaluation", "About the project"]:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception
