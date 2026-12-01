import pytest
from fastapi.testclient import TestClient

from api import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_predict_valid_payload(client):
    payload = {
        "cylinders": 4,
        "displacement": 140.0,
        "horsepower": 90.0,
        "weight": 2500.0,
        "acceleration": 75.0,
        "model_year": 78,
        "origin": "usa",
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200

    data = response.json()
    assert "prediction_mpg" in data
    assert isinstance(data["prediction_mpg"], (int, float))
    assert data["prediction_mpg"] > 0
    assert data.get("unit") == "mpg"
    assert isinstance(data.get("model_run_id"), str) and len(data["model_run_id"]) > 0


def test_predict_rejects_extra_fields(client):
    payload = {
        "cylinders": 4,
        "displacement": 140.0,
        "horsepower": 90.0,
        "weight": 2500.0,
        "acceleration": 75.0,
        "model_year": 78,
        "origin": "usa",
        "unexpected_field": 123,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_rejects_invalid_types_or_bounds(client):
    payload = {
        "cylinders": "four",
        "displacement": -10.0,
        "horsepower": 90.0,
        "weight": 2500.0,
        "acceleration": 10.0,
        "model_year": 78,
        "origin": "mars",
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
