import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

SAMPLE_VALID_PAYLOAD = {
    "rainfall_mm": 795.0,
    "fertilizer_kg": 120.8,
    "sowing_delay_days": 14,
    "irrigation_count": 4,
    "soil_ph": 7.6,
    "farm_acres": 8.66,
    "seed_variety": "HD-2967",
    "tehsil": "Tehsil West",
}


def test_health_endpoint():
    """Test that GET /health returns status 200 and {'status': 'ok'}."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert data["status"] == "ok"


def test_predict_valid_sample():
    """Test POST /predict with valid small sample data returns expected prediction."""
    response = client.post("/predict", json=SAMPLE_VALID_PAYLOAD)
    assert response.status_code == 200
    data = response.json()
    assert "yield_qtl_per_acre" in data
    assert isinstance(data["yield_qtl_per_acre"], (int, float))
    assert data["yield_qtl_per_acre"] > 0
    if "prediction" in data:
        assert data["prediction"] == data["yield_qtl_per_acre"]


def test_predict_invalid_rainfall_exceeds_maximum():
    """Test that rainfall_mm > 2000 is rejected with HTTP 422."""
    payload = SAMPLE_VALID_PAYLOAD.copy()
    payload["rainfall_mm"] = 2001.0
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_invalid_farm_acres_negative():
    """Test that farm_acres < 0 is rejected with HTTP 422."""
    payload = SAMPLE_VALID_PAYLOAD.copy()
    payload["farm_acres"] = -0.5
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_boundary_conditions():
    """Test boundary conditions: rainfall_mm == 2000 and farm_acres == 0."""
    payload = SAMPLE_VALID_PAYLOAD.copy()
    payload["rainfall_mm"] = 2000.0
    payload["farm_acres"] = 0.0
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "yield_qtl_per_acre" in data


def test_predict_missing_required_fields():
    """Test that omitting required fields returns HTTP 422."""
    payload = {
        "rainfall_mm": 500.0,
        "fertilizer_kg": 50.0,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
