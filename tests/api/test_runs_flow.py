"""
API Integration Tests for Runs Flow
"""

import io

import pytest
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def isolated_storage(tmp_path, monkeypatch):
    monkeypatch.setattr("api.routes.runs.RUNS_DIR", tmp_path)


# Test fixtures
@pytest.fixture
def valid_dataset():
    """Valid dataset CSV content"""
    return b"id,age,income\n0,25,50000\n1,35,75000\n2,45,100000"


@pytest.fixture
def valid_predictions():
    """Valid predictions CSV content"""
    return b"y_pred,y_score,y_true\n1,0.8,1\n0,0.3,0\n1,0.7,1"


@pytest.fixture
def empty_file():
    """Empty file content"""
    return b""


@pytest.fixture
def single_line_file():
    """File with only header"""
    return b"a,b,c"


# End-to-end test
def test_runs_endpoint_end_to_end(valid_dataset, valid_predictions):
    """Test full upload flow: upload -> status check"""
    # Create run
    response = client.post(
        "/runs/",
        files={
            "dataset": ("dataset.csv", io.BytesIO(valid_dataset), "text/csv"),
            "predictions": ("predictions.csv", io.BytesIO(valid_predictions), "text/csv"),
        },
        data={"threshold": "0.5"},
    )

    assert response.status_code == 200
    data = response.json()
    assert "run_id" in data
    assert data["status"] == "pending"

    run_id = data["run_id"]

    # Check status
    status_response = client.get(f"/runs/{run_id}/status")
    assert status_response.status_code == 200
    status_data = status_response.json()
    assert status_data["run_id"] == run_id
    assert status_data["status"] == "completed"
    report = client.get(f"/runs/{run_id}/report")
    assert report.json()["models"][0]["errors"] == 0
    assert "# Model Autopsy Report" in client.get(f"/runs/{run_id}/report?format=markdown").text


# Error handling tests
def test_bad_upload_returns_user_friendly_error(empty_file, valid_predictions):
    """Test that empty file returns user-friendly error"""
    response = client.post(
        "/runs/",
        files={
            "dataset": ("dataset.csv", io.BytesIO(empty_file), "text/csv"),
            "predictions": ("predictions.csv", io.BytesIO(valid_predictions), "text/csv"),
        },
        data={"threshold": "0.5"},
    )

    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_single_row_file_returns_error(single_line_file, valid_predictions):
    """Test that file with only header returns error"""
    response = client.post(
        "/runs/",
        files={
            "dataset": ("dataset.csv", io.BytesIO(single_line_file), "text/csv"),
            "predictions": ("predictions.csv", io.BytesIO(valid_predictions), "text/csv"),
        },
        data={"threshold": "0.5"},
    )

    assert response.status_code == 400
    assert "header" in response.json()["detail"].lower() or "row" in response.json()["detail"].lower()


def test_large_file_rejected():
    """Test that files over 10MB are rejected"""
    # Create a file that's just over 10MB
    large_content = b"a,b,c\n" + b"1,2,3\n" * (11 * 1024 * 1024 // 6)

    response = client.post(
        "/runs/",
        files={
            "dataset": ("dataset.csv", io.BytesIO(large_content), "text/csv"),
            "predictions": ("predictions.csv", io.BytesIO(b"y,s,t\n1,0.5,1"), "text/csv"),
        },
        data={"threshold": "0.5"},
    )

    assert response.status_code == 413
    assert "too large" in response.json()["detail"].lower()


def test_nonexistent_run_returns_404():
    """Test that nonexistent run returns 404"""
    response = client.get("/runs/nonexistent123/status")

    assert response.status_code == 404


def test_valid_upload_creates_directories(valid_dataset, valid_predictions, tmp_path, monkeypatch):
    """Test that valid upload creates expected directory structure"""
    # This test verifies the run directory is created properly
    response = client.post(
        "/runs/",
        files={
            "dataset": ("dataset.csv", io.BytesIO(valid_dataset), "text/csv"),
            "predictions": ("predictions.csv", io.BytesIO(valid_predictions), "text/csv"),
        },
        data={"threshold": "0.5"},
    )

    assert response.status_code == 200
    run_id = response.json()["run_id"]

    # Check run_id format
    assert len(run_id) == 8
    assert (tmp_path / run_id / "report.json").is_file()
    assert not list(tmp_path.rglob("*.csv"))


def test_challenger_and_cutoff_are_used(valid_dataset):
    files = {
        "dataset": ("data.csv", valid_dataset),
        "predictions": ("a.csv", b"y_true,y_score\n0,0.4\n1,0.6\n1,0.9\n"),
        "challenger": ("b.csv", b"y_pred\n0\n1\n1\n"),
    }
    response = client.post("/runs/", files=files, data={"threshold": "0.7"})
    assert response.status_code == 200
    run = response.json()["run_id"]
    report = client.get(f"/runs/{run}/report").json()
    assert report["threshold"] == 0.7
    assert report["outcomes"]["Fixed"] == 1
    assert report["models"][0]["metrics"]["recall"] == 0.5
    assert client.post("/runs/", files=files, data={"threshold": "1.2"}).status_code == 422


def test_bad_alignment_writes_no_run(valid_dataset, tmp_path):
    files = {
        "dataset": ("data.csv", valid_dataset),
        "predictions": ("a.csv", b"id,y_true,y_pred\n1,1,0\n0,1,0\n2,0,0\n"),
    }
    response = client.post("/runs/", files=files)
    assert response.status_code == 400
    assert not list(tmp_path.iterdir())


def test_failed_run_never_looks_complete(valid_dataset, valid_predictions, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("internal details")

    monkeypatch.setattr("api.routes.runs.write_bundle", fail)
    response = client.post(
        "/runs/",
        files={"dataset": ("data.csv", valid_dataset), "predictions": ("a.csv", valid_predictions)},
    )
    run = response.json()["run_id"]
    status = client.get(f"/runs/{run}/status").json()
    assert status["status"] == "failed"
    assert "internal details" not in status["message"]
    assert client.get(f"/runs/{run}/report").status_code == 409
