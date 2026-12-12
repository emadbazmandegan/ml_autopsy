"""End-to-end checks for the public example and custom data paths."""

import json
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner
from sklearn.model_selection import StratifiedKFold

from cli import cli
from engine.audit import audit
from engine.blindspots import identify_confident_wrong
from engine.drilldown import find_nearest_neighbors
from engine.ingest import demo_inputs, load_inputs
from engine.report import json_report, markdown
from engine.validate import ValidationError
from examples.demo.generate import HERE, SEED, generate
from ui.visuals import overview

DATA = b"row_id,region,y_true\n01,east,1\n02,west,0\n03,east,0\n"
PREDS = b"row_id,y_score,y_pred\n01,0.5,0\n02,0.25,1\n03,0.8,1\n"


def test_demo_predictions_are_held_out(tmp_path, monkeypatch):
    """Check the rows actually passed to fit and predict_proba, including transforms."""
    from sklearn.pipeline import Pipeline

    train_rows = []
    held_out = []
    original_fit = Pipeline.fit
    original_predict = Pipeline.predict_proba

    def fit(self, x, y, *args, **kwargs):
        train_rows.append(set(x.index))
        return original_fit(self, x, y, *args, **kwargs)

    def predict(self, x, *args, **kwargs):
        held_out.append(set(x.index))
        return original_predict(self, x, *args, **kwargs)

    monkeypatch.setattr(Pipeline, "fit", fit)
    monkeypatch.setattr(Pipeline, "predict_proba", predict)
    generate(tmp_path)
    raw = pd.read_csv(HERE / "adult_dataset.csv")
    y = raw.income.eq(">50K").astype(int)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(raw, y))
    assert len(train_rows) == len(held_out) == 10
    assert held_out[:5] == held_out[5:]
    assert all(not a.intersection(b) for a, b in zip(train_rows, held_out))
    for name in ("adult_predictions.csv", "adult_predictions_rf.csv"):
        saved = pd.read_csv(HERE / name)
        generated = pd.read_csv(tmp_path / name)
        assert saved.row_id.tolist() == list(range(1, len(y) + 1))
        assert saved.y_true.equals(y)
        assert saved.y_pred.equals((saved.y_score >= 0.5).astype(int))
        assert saved.fold.equals(generated.fold)
        assert np.allclose(generated.y_score, saved.y_score, atol=1e-5)
        for fold, (_, test) in enumerate(folds, start=1):
            assert set(saved.index[saved.fold == fold]) == held_out[fold - 1] == set(test)


def test_readme_chart_and_case_study_match_actual_demo():
    result = audit(demo_inputs())
    assert result.counts == {"Fixed": 10, "Regressed": 9, "Both wrong": 5, "Both correct": 71}
    assert [m["errors"] for m in result.models] == [15, 14]
    assert not {"income", "fold", "row_id", "y_true"}.intersection(result.inputs.features)
    assert result.rows.loc[result.rows.Outcome == "Regressed", "B result"].eq("FN").all()
    assert result.rows.loc[result.rows.Outcome == "Fixed", "A result"].eq("FP").all()
    docs = Path(__file__).resolve().parents[1] / "docs"
    assert (docs / "assets/overview.svg").read_text().strip() == overview(result)
    assert (docs / "example-report.md").read_text() == markdown(result)
    assert result.inputs.alignment == "row_id"
    page = (docs / "demo.html").read_text(encoding="utf-8")
    embedded = page.split('<script id="scores" type="application/json">')[1].split("</script>")[0]
    assert json.loads(embedded) == result.rows[["Actual", "A score", "B score"]].to_dict("split")["data"]
    ElementTree.fromstring(overview(result, narrow=True))


def test_cutoff_is_inclusive_and_recomputes_all_outputs():
    inputs = load_inputs(DATA, PREDS, challenger=b"row_id,y_pred\n01,1\n02,0\n03,0\n")
    initial = audit(inputs, min_support=1)
    changed = audit(inputs, 0.9, min_support=1)
    assert initial.rows["A prediction"].tolist() == [1, 0, 1]
    assert changed.rows["A prediction"].tolist() == [0, 0, 0]
    assert changed.rows["B prediction"].equals(initial.rows["B prediction"])
    assert changed.tables[0]["error_type"].tolist() == ["FN", "TN", "TN"]
    assert initial.tables[0]["error_type"].tolist() == ["TP", "TN", "FP"]
    assert initial.counts["Fixed"] == changed.counts["Fixed"] == 1
    assert changed.models[0]["slices"][0]["fn_count"] == 1
    assert json.loads(json_report(changed))["threshold"] == 0.9
    assert "y_score ≥ 0.9" in markdown(changed)


@pytest.mark.parametrize(
    ("source", "reason"),
    [
        (b"row_id,y_pred\n02,1\n01,0\n03,0\n", "order"),
        (b"row_id,y_pred\n1,1\n2,0\n3,0\n", "order"),
        (b"row_id,y_pred\n01,1\n01,0\n03,0\n", "unique"),
        (b"y_score\n0.5\ninf\n0.4\n", "probabilities"),
        (b"y_score\n1.01\n0\n1\n", "probabilities"),
        (b"y_score\nNaN\n0\n0.4\n", "probabilities"),
        (b"y_pred\n2\n0\n1\n", "0 and 1"),
        (b"y_pred,y_true\n1,0\n0,0\n1,0\n", "disagree"),
        (b"y_score,y_score\n1,0\n0,0\n1,0\n", "unique"),
        (b"y_pred\n1\n0,1\n1\n", "header"),
        (b"y_true\n1\n0\n0\n", "predictions"),
    ],
)
def test_invalid_challenger_is_rejected_before_comparison(source, reason):
    with pytest.raises(ValidationError, match=reason):
        load_inputs(DATA, PREDS, challenger=source)


def test_never_infer_ground_truth_from_a_binary_feature_or_prediction():
    with pytest.raises(ValidationError, match="ground truth"):
        load_inputs(b"feature\n0\n1\n", b"y_pred\n0\n1\n")


def test_one_class_and_no_score_is_valid():
    result = audit(load_inputs(b"y_true\n0\n0\n", b"y_pred\n0\n0\n"))
    assert result.models[0]["metrics"]["confusion_matrix"]["matrix"] == [[2, 0], [0, 0]]
    assert "roc_auc" not in result.models[0]["metrics"]
    assert json.loads(json_report(result))["threshold"] is None
    assert result.models[0]["clusters"] == []
    assert "No errors" in markdown(result)
    ElementTree.fromstring(overview(result))


def test_confidence_uses_probability_of_the_chosen_class():
    inputs = load_inputs(b"x,y_true\n2,0\n3,1\n", b"y_score\n0.1\n0.95\n")
    result = audit(inputs, 0.05)
    assert result.models[0]["metrics"]["confident_wrong"]["confident_wrong_count"] == 0
    assert identify_confident_wrong(result.tables[0]).empty


def test_duplicate_neighbors_do_not_return_the_sample():
    df = pd.DataFrame({"x": [1, 1, 1]})
    assert {r["index"] for r in find_nearest_neighbors(df, 2, ["x"])} == {0, 1}


def test_markdown_keeps_uploaded_values_inside_cells():
    data = BytesIO(b"group,y_true\n<script>|foo,0\n<script>|foo,0\n")
    report = markdown(audit(load_inputs(data, b"y_pred\n1\n1\n"), min_support=1))
    assert "<script>" not in report
    assert "&lt;script>" in report
    assert r"\|foo" in report


@pytest.mark.parametrize(
    ("fmt", "files"),
    [("json", {"report.json"}), ("markdown", {"report.md"}), ("both", {"report.json", "report.md"})],
)
def test_console_bundle_lists_existing_files_only(tmp_path, fmt, files):
    result = CliRunner().invoke(cli, ["demo", "--format", fmt, "-o", str(tmp_path)])
    assert result.exit_code == 0, result.output
    index = json.loads((tmp_path / "results_index.json").read_text())
    assert {p.name for p in tmp_path.iterdir()} == files | {"results_index.json"}
    assert {artifact["path"] for artifact in index["artifacts"].values()} == files
    for artifact in index["artifacts"].values():
        assert artifact["size_bytes"] == (tmp_path / artifact["path"]).stat().st_size > 0
