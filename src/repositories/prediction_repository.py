"""Repository contract for prediction persistence and history."""

from typing import Any

from sqlalchemy.orm import Session

from src.domain.prediction import Prediction


class PredictionRepository:
    """Manage historical predictions associated with users."""

    @staticmethod
    def create_prediction(
        db: Session,
        user_id: int,
        song_features: dict[str, Any],
        predicted_popularity: float,
        model_version: str,
    ) -> Prediction:
        """Create a prediction for an authenticated user.

        Requirements:
        - user_id must come from the authenticated JWT user.
        - Store the original validated song features.
        - Store the predicted popularity between 0 and 100.
        - Store the actual model version.
        - Add and flush the prediction using the provided session.
        - Do not commit inside this repository.
        - Return the created Prediction entity.
        """
        prediction = Prediction(
            user_id=user_id,
            song_features=song_features,
            predicted_popularity=predicted_popularity,
            model_version=model_version,
        )
        db.add(prediction)
        db.flush()
        return prediction

    @staticmethod
    def get_predictions_by_user(
        db: Session,
        user_id: int,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Prediction]:
        """Return the prediction history of a specific user.

        Requirements:
        - Filter predictions by authenticated user_id.
        - Order by created_at descending.
        - Use prediction_id descending as a secondary order.
        - Apply limit and offset for pagination.
        - Return an empty list when no predictions exist.
        """
        return (
            db.query(Prediction)
            .filter(Prediction.user_id == user_id)
            .order_by(Prediction.created_at.desc(), Prediction.prediction_id.desc())
            .offset(offset)
            .limit(limit)
            .all()
        )
