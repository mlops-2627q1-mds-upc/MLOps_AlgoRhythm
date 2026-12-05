import pytest
import numpy as np

from src.domain.user import User, UserRole
from src.domain import UserService
from src.domain.prediction_service import (
    InvalidPredictionInputError,
    ModelUnavailableError,
    PredictionService,
)

# USER

def test_user_exposes_id_username_and_role():
    user = User(
        user_id=1,
        username="anna",
        hashed_password="encoded-hash",
        role=UserRole.USER,
    )

    assert user.get_id() == "1"
    assert user.get_username() == "anna"
    assert user.role == UserRole.USER


def test_admin_role_is_reported_by_is_admin():
    admin = User(
        username="root",
        hashed_password="encoded-hash",
        role=UserRole.ADMIN,
    )
    normal = User(
        username="anna",
        hashed_password="encoded-hash",
        role=UserRole.USER,
    )

    assert admin.is_admin() is True
    assert normal.is_admin() is False


def test_user_service_ensure_owner_or_admin_allows_owner():
    owner = User(
        user_id=1,
        username="anna",
        hashed_password="encoded-hash",
        role=UserRole.USER,
    )

    UserService.ensure_owner_or_admin(owner, owner)


def test_user_service_ensure_owner_or_admin_allows_admin_for_other_user():
    target = User(
        user_id=1,
        username="anna",
        hashed_password="encoded-hash",
        role=UserRole.USER,
    )
    admin = User(
        user_id=99,
        username="admin",
        hashed_password="encoded-hash",
        role=UserRole.ADMIN,
    )

    UserService.ensure_owner_or_admin(target, admin)


def test_user_service_ensure_owner_or_admin_rejects_other_user():
    target = User(
        user_id=1,
        username="anna",
        hashed_password="encoded-hash",
        role=UserRole.USER,
    )
    other_user = User(
        user_id=2,
        username="bob",
        hashed_password="encoded-hash",
        role=UserRole.USER,
    )

    with pytest.raises(PermissionError, match="own account"):
        UserService.ensure_owner_or_admin(target, other_user)


def test_user_service_can_change_role_rules():
    normal_user = User(
        user_id=1,
        username="anna",
        hashed_password="encoded-hash",
        role=UserRole.USER,
    )
    admin = User(
        user_id=2,
        username="admin",
        hashed_password="encoded-hash",
        role=UserRole.ADMIN,
    )

    UserService.can_change_role(normal_user, None)

    with pytest.raises(PermissionError):
        UserService.can_change_role(normal_user, UserRole.ADMIN)

    UserService.can_change_role(admin, UserRole.ADMIN)
    
# PREDICTIONS
class _DummyEstimator:
    feature_names_in_ = np.array(["danceability", "energy", "genre_pop", "genre_rock"])

    def __init__(self, value: float = 73.456):
        self.value = value
        self.last_df = None

    def predict(self, df):
        self.last_df = df
        return np.array([self.value])


def test_prediction_service_encodes_genre_and_rounds_score():
    estimator = _DummyEstimator(value=73.456)
    features = {"danceability": 0.7, "energy": 0.8, "genre": "pop"}

    score, saved = PredictionService.run_prediction(
        model=estimator,
        model_version="random_forest_v1",
        features_dict=features,
        db=None,
        current_user=None,
        save_for_user=False,
    )

    assert score == 73.46
    assert saved is None
    assert estimator.last_df["genre_pop"].iloc[0] == 1
    assert estimator.last_df["genre_rock"].iloc[0] == 0


def test_prediction_service_raises_when_model_unavailable():
    with pytest.raises(ModelUnavailableError):
        PredictionService.run_prediction(
            model=None,
            model_version="random_forest_v1",
            features_dict={"danceability": 0.7, "genre": "pop"},
        )


def test_prediction_service_raises_when_feature_names_missing():
    class _EstimatorWithoutFeatures:
        def predict(self, df):
            return [50.0]

    with pytest.raises(InvalidPredictionInputError):
        PredictionService.run_prediction(
            model=_EstimatorWithoutFeatures(),
            model_version="random_forest_v1",
            features_dict={"danceability": 0.7, "genre": "pop"},
        )