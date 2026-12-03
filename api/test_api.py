from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient
from server import app

client = TestClient(app)

VALID_PAYLOAD = {
    "age": 63, "sex": 1, "cp": 3, "trestbps": 145,
    "chol": 233, "fbs": 1, "restecg": 0, "thalach": 150,
    "exang": 0, "oldpeak": 2.3, "slope": 0, "ca": 0, "thal": 1
}

def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"healthy": "true"}

@patch("server.get_model")
def test_predict_success(mock_get_model):
    mock_model = MagicMock()
    mock_model.predict.return_value = [1]
    mock_get_model.return_value = mock_model
    
    response = client.post("/predict", json=VALID_PAYLOAD)
    
    assert response.status_code == 200
    assert response.json() == {"prediction": 1}
    mock_model.predict.assert_called_once()

@patch("server.get_model")
def test_predict_internal_error(mock_get_model):
    mock_get_model.side_effect = RuntimeError("Failed to connect to MLflow")
    response = client.post("/predict", json=VALID_PAYLOAD)
    
    assert response.status_code == 503
    assert "Model unavailable" in response.json()["detail"]

def test_predict_validation_error_invalid_type():
    payload = VALID_PAYLOAD.copy()
    payload["age"] = "inválido"
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_validation_error_missing_field():
    payload = VALID_PAYLOAD.copy()
    del payload["age"]
    response = client.post("/predict", json=payload)
    assert response.status_code == 422