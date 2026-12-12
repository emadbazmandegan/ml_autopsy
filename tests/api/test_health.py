"""
Tests for FastAPI health endpoint
"""

from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health_endpoint_ok():
    """Test that the health endpoint returns 200 with expected payload"""
    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()
    assert data["status"] == "ok"
    assert data["service"] == "model-autopsy"


def test_health_endpoint_method_not_allowed():
    """Test that POST to health endpoint is not allowed"""
    response = client.post("/health")
    assert response.status_code == 405


def test_imports_smoke():
    """Test that key modules can be imported without errors"""
    assert app.title == "Model Autopsy"
    assert app.version == "0.2.0"
    assert "/runs/" in app.openapi()["paths"]
