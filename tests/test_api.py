"""Endpoint tests for the FastAPI prediction service."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import main as api
from src.config import MODELS_DIR, PROCESSED_DATA_DIR, TEST_FILE

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.api.security import hash_password
from src.database import Base, get_db
from src.domain.user import User, UserRole
from src.api.schemas import *


@pytest.mark.integration
def test_health_with_real_trained_model():
    """Check the health endpoint after the real model loads at startup."""
    model_path = MODELS_DIR / "random_forest.pkl"
    if not model_path.exists():
        pytest.skip("Real model is unavailable; run dvc pull or dvc repro")

    with TestClient(api.app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": "true"}


@pytest.mark.integration
def test_predict_with_real_trained_model():
    """Exercise the HTTP endpoint with the trained artifact and a held-out row."""
    model_path = MODELS_DIR / "random_forest.pkl"
    test_path = PROCESSED_DATA_DIR / TEST_FILE
    if not model_path.exists() or not test_path.exists():
        pytest.skip("Real model or processed test data is unavailable; run dvc pull or dvc repro")

    row = pd.read_csv(test_path).iloc[0]
    genre_columns = [column for column in row.index if column.startswith("genre_")]
    payload = {
        "danceability": float(row["danceability"]),
        "energy": float(row["energy"]),
        "key": int(row["key"]),
        "loudness": float(row["loudness"]),
        "mode": int(row["mode"]),
        "speechiness": float(row["speechiness"]),
        "acousticness": float(row["acousticness"]),
        "instrumentalness": float(row["instrumentalness"]),
        "liveness": float(row["liveness"]),
        "valence": float(row["valence"]),
        "tempo": float(row["tempo"]),
        "duration_ms": int(row["duration_ms"]),
        "explicit": int(row["explicit"]),
        "genre": next(
            (column.removeprefix("genre_") for column in genre_columns if row[column] == 1),
            "unknown",
        ),
    }

    previous_overrides = api.app.dependency_overrides.copy()
    api.app.dependency_overrides[get_db] = _override_get_db
    Base.metadata.create_all(bind=api_test_engine)
    try:
        with TestClient(api.app) as client:
            _, headers = _register_and_login(client, "real_model_user")
            response = client.post(
                "/predict?save=false",
                json=payload,
                headers=headers,
            )
    finally:
        api.app.dependency_overrides.clear()
        api.app.dependency_overrides.update(previous_overrides)
        Base.metadata.drop_all(bind=api_test_engine)

    assert response.status_code == 200, response.text
    prediction = response.json()["predicted_popularity"]
    assert np.isfinite(prediction)
    assert 0 <= prediction <= 100
    
# TESTS WITH MOCKS
class _FakePredictionModel:
    feature_names_in_ = np.array(
        [
            "danceability",
            "energy",
            "key",
            "loudness",
            "mode",
            "speechiness",
            "acousticness",
            "instrumentalness",
            "liveness",
            "valence",
            "tempo",
            "duration_ms",
            "explicit",
            "genre_pop",
            "genre_rock",
        ]
    )

    def predict(self, df):
        return np.full(len(df), 75.4)


api_test_engine = create_engine(
    "sqlite:///:memory:",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
ApiTestingSessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=api_test_engine,
)

API_TEST_PASSWORD = "TestPassword123!"
SAMPLE_PAYLOAD = {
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


def _override_get_db():
    with ApiTestingSessionLocal() as db:
        yield db


@pytest.fixture
def auth_api_client():
    previous_overrides = api.app.dependency_overrides.copy()
    previous_model = getattr(api.app.state, "model", None)
    previous_version = getattr(api.app.state, "model_version", None)

    api.app.dependency_overrides[get_db] = _override_get_db

    try:
        Base.metadata.create_all(bind=api_test_engine)
        with TestClient(api.app) as test_client:
            # Después del lifespan, para que no lo pise el modelo real
            api.app.state.model = _FakePredictionModel()
            api.app.state.model_version = "random_forest_v1"
            yield test_client
    finally:
        api.app.dependency_overrides.clear()
        api.app.dependency_overrides.update(previous_overrides)
        api.app.state.model = previous_model
        api.app.state.model_version = previous_version
        Base.metadata.drop_all(bind=api_test_engine)


def _register_and_login(client, username="anna", role=UserRole.USER):
    if role == UserRole.ADMIN:
        with ApiTestingSessionLocal() as db:
            admin = User(
                username=username,
                hashed_password=hash_password(API_TEST_PASSWORD),
                role=UserRole.ADMIN,
            )
            db.add(admin)
            db.commit()
    else:
        resp = client.post(
            "/users",
            json={"username": username, "password": API_TEST_PASSWORD},
        )
        assert resp.status_code == 201, resp.text

    login_resp = client.post(
        "/auth/login",
        json={"username": username, "password": API_TEST_PASSWORD},
    )
    assert login_resp.status_code == 200, login_resp.text
    token = login_resp.json()["access_token"]

    with ApiTestingSessionLocal() as db:
        user = db.query(User).filter(User.username == username).first()
        user_id = user.user_id

    return user_id, {"Authorization": f"Bearer {token}"}


def test_predict_endpoint_requires_auth(auth_api_client):
    response = auth_api_client.post("/predict", json=SAMPLE_PAYLOAD)
    assert response.status_code == 401


def test_predict_endpoint_saves_and_lists_user_predictions(auth_api_client):
    user_id, headers = _register_and_login(auth_api_client, "anna")

    predict_resp = auth_api_client.post(
        "/predict",
        json=SAMPLE_PAYLOAD,
        headers=headers,
    )
    assert predict_resp.status_code == 200, predict_resp.text
    data = predict_resp.json()
    assert data["predicted_popularity"] == 75.4
    assert data["prediction_id"] is not None

    history_resp = auth_api_client.get(
        f"/users/{user_id}/predictions",
        headers=headers,
    )
    assert history_resp.status_code == 200, history_resp.text
    history = history_resp.json()
    assert len(history) == 1
    assert history[0]["user_id"] == user_id
    assert history[0]["predicted_popularity"] == 75.4


def test_predict_endpoint_without_saving(auth_api_client):
    user_id, headers = _register_and_login(auth_api_client, "anna")

    predict_resp = auth_api_client.post(
        "/predict?save=false",
        json=SAMPLE_PAYLOAD,
        headers=headers,
    )
    assert predict_resp.status_code == 200, predict_resp.text
    assert predict_resp.json()["saved"] is False
    assert predict_resp.json()["prediction_id"] is None

    history_resp = auth_api_client.get(
        f"/users/{user_id}/predictions",
        headers=headers,
    )
    assert history_resp.status_code == 200
    assert history_resp.json() == []


def test_user_predictions_permissions_and_admin_access(auth_api_client):
    anna_id, anna_headers = _register_and_login(auth_api_client, "anna")
    _, bob_headers = _register_and_login(auth_api_client, "bob")
    _, admin_headers = _register_and_login(auth_api_client, "admin", role=UserRole.ADMIN)

    auth_api_client.post("/predict", json=SAMPLE_PAYLOAD, headers=anna_headers)

    assert (
        auth_api_client.get(f"/users/{anna_id}/predictions", headers=bob_headers).status_code
        == 403
    )

    admin_resp = auth_api_client.get(
        f"/users/{anna_id}/predictions",
        headers=admin_headers,
    )
    assert admin_resp.status_code == 200
    assert len(admin_resp.json()) == 1


def test_user_predictions_nonexistent_user_returns_404(auth_api_client):
    _, admin_headers = _register_and_login(auth_api_client, "admin", role=UserRole.ADMIN)

    resp = auth_api_client.get("/users/99999/predictions", headers=admin_headers)
    assert resp.status_code == 404
