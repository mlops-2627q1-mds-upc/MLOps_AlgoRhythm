
"""Unit tests for prediction HTTP contract and monitoring."""

from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from src.api import main as api


@pytest.fixture
def client():
    return TestClient(api.app)


@pytest.fixture
def fake_model(monkeypatch):
    model = Mock()

    model.feature_names_in_ = [
        "danceability",
        "energy",
        "tempo",
        "genre_pop",
        "genre_rock",
    ]

    model.predict.return_value = [75.4567]

    monkeypatch.setattr(api, "model", model)

    return model


@pytest.fixture
def metrics(monkeypatch):
    counter = Mock()
    histogram = Mock()

    monkeypatch.setattr(
        api, "PREDICTIONS_TOTAL", counter
    )

    monkeypatch.setattr(
        api, "PREDICTED_POPULARITY", histogram
    )

    return counter, histogram


@pytest.fixture
def payload():
    return {
        "danceability": 0.65,
        "energy": 0.82,
        "key": 5,
        "loudness": -4.2,
        "mode": 1,
        "speechiness": 0.05,
        "acousticness": 0.12,
        "instrumentalness": 0.001,
        "liveness": 0.18,
        "valence": 0.55,
        "tempo": 122.0,
        "duration_ms": 210000,
        "explicit": 0,
        "genre": "pop",
    }


def test_predict_success_and_metrics(
    client, fake_model, metrics, payload
):
    counter, histogram = metrics

    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert response.json() == {
        "predicted_popularity": 75.46
    }

    counter.inc.assert_called_once_with()
    histogram.observe.assert_called_once_with(75.4567)


def test_predict_unknown_genre(
    client, fake_model, metrics, payload
):
    counter, histogram = metrics

    payload["genre"] = "unknown_genre"

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
    assert response.json()["detail"] == (
        "Unknown genre: unknown_genre"
    )

    fake_model.predict.assert_not_called()
    counter.inc.assert_not_called()
    histogram.observe.assert_not_called()


def test_predict_model_unavailable(
    client, monkeypatch, metrics, payload
):
    counter, histogram = metrics

    monkeypatch.setattr(api, "model", None)

    response = client.post("/predict", json=payload)

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "El modelo no se encuentra disponible."
    )

    counter.inc.assert_not_called()
    histogram.observe.assert_not_called()


def test_predict_inference_error(
    client, fake_model, metrics, payload
):
    counter, histogram = metrics

    fake_model.predict.side_effect = RuntimeError(
        "Inference failed"
    )

    response = client.post("/predict", json=payload)

    assert response.status_code == 500
    assert "Inference failed" in response.json()["detail"]

    counter.inc.assert_not_called()
    histogram.observe.assert_not_called()
