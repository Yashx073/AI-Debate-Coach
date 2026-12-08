from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.analysis import SAMPLE_TEXT

APP = Path(__file__).resolve().parents[1] / "app.py"


def button(app, label):
    return next(widget for widget in app.button if widget.label == label)


def test_sample_rehearsal_edit_and_input_switch():
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception
    assert button(app, "Analyze recording").disabled
    button(app, "Try a sample transcript").click().run()
    assert not app.exception
    assert app.session_state["report"]["transcript"] == SAMPLE_TEXT
    app.text_area[0].input("First claim. Second claim.").run()
    assert "report" not in app.session_state
    app.number_input[0].set_value(2).run()
    button(app, "Analyze transcript").click().run()
    assert not app.exception
    assert [metric.value for metric in app.metric][:2] == ["4", "120"]
    app.radio[0].set_value("Recording").run()
    assert "report" not in app.session_state
