from datetime import datetime, timezone

from sqlalchemy import (
    CheckConstraint,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
)

from src.database import Base
from sqlalchemy.orm import relationship


class Prediction(Base):
    """A successful prediction associated with an authenticated user."""

    __tablename__ = "predictions"
    user = relationship("User", back_populates="predictions")

    prediction_id = Column(
        Integer,
        primary_key=True,
        autoincrement=True,
    )

    user_id = Column(
        Integer,
        ForeignKey("users.user_id", ondelete="CASCADE"),
        nullable=False,
    )

    song_features = Column(
        JSON,
        nullable=False,
    )

    predicted_popularity = Column(
        Float,
        nullable=False,
    )

    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    model_version = Column(
        String(128),
        nullable=False,
    )

    __table_args__ = (
        CheckConstraint(
            "predicted_popularity >= 0 "
            "AND predicted_popularity <= 100",
            name="ck_predictions_popularity_range",
        ),
        Index(
            "ix_predictions_user_created_at",
            "user_id",
            "created_at",
        ),
    )
