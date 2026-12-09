import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from src.database import Base
from src.domain.prediction import Prediction
from src.domain.user import User, UserRole


@pytest.fixture()
def db_session():
    engine = create_engine("sqlite:///:memory:")

    @event.listens_for(engine, "connect")
    def enable_sqlite_foreign_keys(dbapi_connection, connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine)

    try:
        with SessionLocal() as session:
            yield session
    finally:
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def test_prediction_instantiation_and_fields():
    features = {
        "danceability": 0.78,
        "energy": 0.85,
        "tempo": 124.0,
        "genre": "pop",
    }

    prediction = Prediction(
        song_features=features,
        predicted_popularity=82.5,
        model_version="random_forest_v1",
    )

    assert prediction.song_features == features
    assert prediction.predicted_popularity == 82.5
    assert prediction.model_version == "random_forest_v1"


def test_prediction_user_relationship_bidirectional(db_session):
    user = User(
        username="anna",
        hashed_password="encoded-hash",
        role=UserRole.USER,
    )
    features = {"danceability": 0.65, "genre": "rock"}

    prediction = Prediction(
        user=user,
        song_features=features,
        predicted_popularity=68.0,
        model_version="random_forest_v1",
    )

    db_session.add(user)
    db_session.commit()
    db_session.refresh(user)
    db_session.refresh(prediction)

    assert prediction.prediction_id is not None
    assert prediction.user_id == user.user_id
    assert prediction.user is user
    assert len(user.predictions) == 1
    assert user.predictions[0].prediction_id == prediction.prediction_id


def test_deleting_user_deletes_associated_predictions(db_session):
    user = User(
        username="anna",
        hashed_password="encoded-hash",
        role=UserRole.USER,
    )
    p1 = Prediction(
        user=user,
        song_features={"danceability": 0.5, "genre": "pop"},
        predicted_popularity=60.0,
        model_version="random_forest_v1",
    )
    p2 = Prediction(
        user=user,
        song_features={"danceability": 0.9, "genre": "electronic"},
        predicted_popularity=91.0,
        model_version="random_forest_v1",
    )

    db_session.add(user)
    db_session.commit()

    p1_id = p1.prediction_id
    p2_id = p2.prediction_id

    assert db_session.query(Prediction).count() == 2

    db_session.delete(user)
    db_session.commit()

    assert db_session.query(Prediction).count() == 0

    assert db_session.query(Prediction).filter_by(
        prediction_id=p1_id
    ).first() is None

    assert db_session.query(Prediction).filter_by(
        prediction_id=p2_id
    ).first() is None