from typing import Any
import pandas as pd
from sqlalchemy.orm import Session

from src.domain.prediction import Prediction
from src.domain.user import User
from src.repositories.prediction_repository import PredictionRepository


class ModelUnavailableError(RuntimeError):
    """Raised when the ML model is not loaded."""


class InvalidPredictionInputError(ValueError):
    """Raised when input features cannot be processed for inference."""

class UnknownGenreError(InvalidPredictionInputError):
    """Raised when the requested genre is not supported."""

class PredictionService:
    @staticmethod
    def _build_features_dataframe(
        features_dict: dict[str, Any],
        feature_names_in: Any,
    ) -> pd.DataFrame:
        data_dict = dict(features_dict)
        genre_val = data_dict.pop("genre", None)

        if feature_names_in is None:
            raise InvalidPredictionInputError("Model does not expose feature_names_in_.")

        input_data: dict[str, Any] = {col: 0 for col in feature_names_in}

        for key, val in data_dict.items():
            if key in input_data and val is not None:
                input_data[key] = val

        genre_column = f"genre_{genre_val}"

        if genre_column not in input_data:
            raise UnknownGenreError(
                f"Unknown genre: {genre_val}"
            )

        input_data[genre_column] = 1

        return pd.DataFrame([input_data])

    @staticmethod
    def predict_popularity(
        model: Any,
        features_dict: dict[str, Any],
    ) -> float:
        """Run inference without persisting the prediction."""

        if model is None:
            raise ModelUnavailableError("Model not available.")

        try:
            input_df = PredictionService._build_features_dataframe(
                features_dict=features_dict,
                feature_names_in=getattr(
                    model, "feature_names_in_", None
                ),
            )

            return float(model.predict(input_df)[0])

        except InvalidPredictionInputError:
            raise

        except Exception as exc:
            raise InvalidPredictionInputError(
                str(exc)
            ) from exc

    @staticmethod
    def run_prediction(
        *,
        model: Any,
        model_version: str,
        features_dict: dict[str, Any],
        db: Session | None = None,
        current_user: User | None = None,
        save_for_user: bool = True,
    ) -> tuple[float, Prediction | None]:
        predicted_popularity = round(
            PredictionService.predict_popularity(
                model=model,
                features_dict=features_dict,
            ),
            2,
        )

        saved_prediction: Prediction | None = None
        if current_user is not None and save_for_user:
            if db is None:
                raise RuntimeError("Required user is logged in.")
            saved_prediction = PredictionRepository.create_prediction(
                db=db,
                user_id=current_user.user_id,
                song_features=features_dict,
                predicted_popularity=predicted_popularity,
                model_version=model_version,
            )

        return predicted_popularity, saved_prediction

    @staticmethod
    def get_user_predictions(db: Session, user_id: int) -> list[Prediction]:
        return PredictionRepository.get_predictions_by_user(db, user_id)