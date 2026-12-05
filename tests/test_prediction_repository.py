import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.api.security import hash_password
from src.database import Base
from src.domain.prediction import Prediction
from src.domain.user import UserRole
from src.repositories.prediction_repository import PredictionRepository
from src.repositories.user_repository import UserRepository


test_engine = create_engine(
    "sqlite:///:memory:",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)


@event.listens_for(test_engine, "connect")
def _set_sqlite_pragma(dbapi_connection, _connection_record):
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


TestingSessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=test_engine,
)


@pytest.fixture
def db_session():
    Base.metadata.create_all(bind=test_engine)
    session = TestingSessionLocal()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(bind=test_engine)


def _create_user(db, username="anna", role=UserRole.USER):
    user = UserRepository.create_user(
        db=db,
        username=username,
        hashed_password=hash_password("TestPassword123!"),
        role=role,
    )
    db.commit()
    db.refresh(user)
    return user


def test_create_and_get_predictions_by_user(db_session):
    anna = _create_user(db_session, "anna")
    bob = _create_user(db_session, "bob")

    p1 = PredictionRepository.create_prediction(
        db=db_session,
        user_id=anna.user_id,
        song_features={"danceability": 0.7, "genre": "pop"},
        predicted_popularity=72.5,
        model_version="random_forest_v1",
    )
    p2 = PredictionRepository.create_prediction(
        db=db_session,
        user_id=anna.user_id,
        song_features={"danceability": 0.4, "genre": "rock"},
        predicted_popularity=55.0,
        model_version="random_forest_v1",
    )
    PredictionRepository.create_prediction(
        db=db_session,
        user_id=bob.user_id,
        song_features={"danceability": 0.8, "genre": "pop"},
        predicted_popularity=80.0,
        model_version="random_forest_v1",
    )
    db_session.commit()

    assert p1.prediction_id is not None
    assert p2.prediction_id is not None

    anna_list = PredictionRepository.get_predictions_by_user(db_session, anna.user_id)
    assert len(anna_list) == 2
    assert {item.prediction_id for item in anna_list} == {p1.prediction_id, p2.prediction_id}


def test_create_prediction_uses_flush_and_respects_rollback(db_session):
    anna = _create_user(db_session, "anna")

    PredictionRepository.create_prediction(
        db=db_session,
        user_id=anna.user_id,
        song_features={"danceability": 0.6, "genre": "pop"},
        predicted_popularity=68.25,
        model_version="random_forest_v1",
    )

    assert len(PredictionRepository.get_predictions_by_user(db_session, anna.user_id)) == 1

    db_session.rollback()

    assert PredictionRepository.get_predictions_by_user(db_session, anna.user_id) == []


def test_delete_user_cascades_predictions(db_session):
    anna = _create_user(db_session, "anna")

    PredictionRepository.create_prediction(
        db=db_session,
        user_id=anna.user_id,
        song_features={"danceability": 0.8, "genre": "pop"},
        predicted_popularity=78.0,
        model_version="random_forest_v1",
    )
    db_session.commit()

    UserRepository.delete_user(db_session, anna)
    db_session.commit()

    assert db_session.query(Prediction).filter(Prediction.user_id == anna.user_id).all() == []