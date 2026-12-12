
"""Unit tests for prediction inference."""

from unittest.mock import Mock
from src.domain.prediction import Prediction
from src.domain.user import User
from src.repositories.prediction_repository import PredictionRepository

import pytest

from src.domain.prediction_service import (
    PredictionService,
    ModelUnavailableError,
    InvalidPredictionInputError,
    UnknownGenreError,
)


@pytest.fixture
def fake_model():
    model = Mock()

    model.feature_names_in_ = [
        "danceability",
        "energy",
        "tempo",
        "genre_pop",
        "genre_rock",
    ]

    model.predict.return_value = [75.4567]

    return model


@pytest.fixture
def features():
    return {
        "danceability": 0.65,
        "energy": 0.82,
        "tempo": 122.0,
        "genre": "pop",
    }


def test_predict_popularity_returns_raw_value(
    fake_model, features
):
    result = PredictionService.predict_popularity(
        model=fake_model,
        features_dict=features,
    )

    assert result == pytest.approx(75.4567)
    fake_model.predict.assert_called_once()


def test_prediction_preserves_feature_order(
    fake_model, features
):
    PredictionService.predict_popularity(
        model=fake_model,
        features_dict=features,
    )

    dataframe = fake_model.predict.call_args.args[0]

    assert list(dataframe.columns) == list(
        fake_model.feature_names_in_
    )

    assert dataframe.iloc[0].to_dict() == {
        "danceability": 0.65,
        "energy": 0.82,
        "tempo": 122.0,
        "genre_pop": 1,
        "genre_rock": 0,
    }


def test_prediction_does_not_modify_original_features(
    fake_model, features
):
    original = features.copy()

    PredictionService.predict_popularity(
        model=fake_model,
        features_dict=features,
    )

    assert features == original


def test_prediction_rejects_unknown_genre(
    fake_model, features
):
    features["genre"] = "unknown_genre"

    with pytest.raises(UnknownGenreError):
        PredictionService.predict_popularity(
            model=fake_model,
            features_dict=features,
        )

    fake_model.predict.assert_not_called()


def test_prediction_rejects_unavailable_model(features):
    with pytest.raises(ModelUnavailableError):
        PredictionService.predict_popularity(
            model=None,
            features_dict=features,
        )


def test_prediction_rejects_missing_model_features(
    fake_model, features
):
    fake_model.feature_names_in_ = None

    with pytest.raises(InvalidPredictionInputError):
        PredictionService.predict_popularity(
            model=fake_model,
            features_dict=features,
        )


def test_prediction_handles_model_error(
    fake_model, features
):
    fake_model.predict.side_effect = RuntimeError(
        "Inference failed"
    )

    with pytest.raises(
        InvalidPredictionInputError,
        match="Inference failed",
    ):
        PredictionService.predict_popularity(
            model=fake_model,
            features_dict=features,
        )


def test_run_prediction_without_persistence(
    fake_model, features
):
    popularity, saved_prediction = (
        PredictionService.run_prediction(
            model=fake_model,
            model_version="random_forest_v1",
            features_dict=features,
            save_for_user=False,
        )
    )

    assert popularity == pytest.approx(75.46)
    assert saved_prediction is None


def test_run_prediction_requires_database_for_authenticated_user(
    fake_model, features
):
    user = Mock(spec=User)
    user.user_id = 1

    with pytest.raises(RuntimeError):
        PredictionService.run_prediction(
            model=fake_model,
            model_version="random_forest_v1",
            features_dict=features,
            current_user=user,
            save_for_user=True,
        )


def test_run_prediction_saves_for_authenticated_user(
    fake_model, features, monkeypatch
):
    user = Mock(spec=User)
    user.user_id = 1

    db = Mock()
    saved = Mock(spec=Prediction)

    create_prediction = Mock(return_value=saved)

    monkeypatch.setattr(
        PredictionRepository,
        "create_prediction",
        create_prediction,
    )

    popularity, saved_prediction = (
        PredictionService.run_prediction(
            model=fake_model,
            model_version="random_forest_v1",
            features_dict=features,
            db=db,
            current_user=user,
            save_for_user=True,
        )
    )

    assert popularity == pytest.approx(75.46)
    assert saved_prediction is saved

    create_prediction.assert_called_once_with(
        db=db,
        user_id=1,
        song_features=features,
        predicted_popularity=75.46,
        model_version="random_forest_v1",
    )


def test_get_user_predictions(monkeypatch):
    db = Mock()

    expected = [
        Mock(spec=Prediction),
        Mock(spec=Prediction),
    ]

    get_predictions = Mock(return_value=expected)

    monkeypatch.setattr(
        PredictionRepository,
        "get_predictions_by_user",
        get_predictions,
    )

    result = PredictionService.get_user_predictions(
        db=db,
        user_id=1,
    )

    assert result == expected

    get_predictions.assert_called_once_with(db, 1)
