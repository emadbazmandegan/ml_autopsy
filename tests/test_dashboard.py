"""Exercise the actual Streamlit entry point using its headless test client."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "ui/app.py"


def dashboard():
    return AppTest.from_file(str(APP), default_timeout=45).run()


def test_demo_is_ready_and_threshold_flows_to_export():
    app = dashboard()
    assert not app.exception
    assert len(app.dataframe[0].value) == 19
    app.slider[0].set_value(0.7).run()
    assert len(app.dataframe[0].value) == 17
    app.session_state["view"] = "Export"
    app.run()
    assert not app.exception
    assert len(app.download_button) == 3
    assert "y_score ≥ 0.7" in app.code[0].value
    assert "introduced **12**" in app.code[0].value
    next(b for b in app.button if b.label == "Reset").click().run()
    assert app.slider[0].value == 0.5
    assert "introduced **9**" in app.code[0].value


def test_groups_and_diagnostics():
    app = dashboard()
    app.session_state["view"] = "Groups"
    app.run()
    assert app.dataframe[0].value.Rows.min() >= 10
    app.number_input[0].set_value(20).run()
    assert app.dataframe[0].value.Rows.min() >= 20
    app.session_state["view"] = "Diagnostics"
    app.run()
    assert not app.exception
    app.radio[0].set_value("Random forest").run()
    next(b for b in app.button if b.label == "Fit error model").click().run()
    assert not app.exception
    assert "importance_mean" in app.dataframe[-1].value.columns


def test_uploaded_label_only_model_replaces_the_demo():
    app = dashboard()
    app.button[0].click().run()
    app.file_uploader[0].upload("data.csv", b"row_id,age,y_true\n1,42,0\n2,37,1\n", "text/csv")
    app.file_uploader[2].upload("pred.csv", b"row_id,y_pred\n1,0\n2,0\n", "text/csv")
    next(b for b in app.button if b.label == "Run audit").click().run()
    assert not app.exception
    assert not app.slider
    assert app.dataframe[0].value["A result"].tolist() == ["FN"]
    assert "B prediction" not in app.dataframe[0].value
    app.button[0].click().run()
    next(b for b in app.button if b.label == "Use the Adult example").click().run()
    assert not app.exception
    assert len(app.dataframe[0].value) == 19
