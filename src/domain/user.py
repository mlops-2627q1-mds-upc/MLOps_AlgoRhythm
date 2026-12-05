import enum
from sqlalchemy import Column, Enum, Integer, String
from sqlalchemy.orm import Session, relationship
from typing import TYPE_CHECKING, Any
from src.domain.prediction import Prediction

from src.database import Base

if TYPE_CHECKING:
    from src.domain.prediction import Prediction


class UserRole(str, enum.Enum):
    ADMIN = "ADMIN"
    USER = "USER"

# TODO: check fields
class User(Base):
    __tablename__ = "users"

    user_id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    username = Column(String, unique=True, index=True)
    hashed_password = Column(String, nullable=False)
    role = Column(Enum(UserRole), default=UserRole.USER)
    predictions = relationship(
        "Prediction",
        back_populates="user",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    def get_id(self) -> str:
        """Return the user's identifier in the string form used by the UML."""
        return str(self.user_id)

    def get_username(self) -> str:
        """Return the user's username."""
        return self.username

    def is_admin(self) -> bool:
        """Return whether this user has the administrator role."""
        return self.role == UserRole.ADMIN

    def add_prediction(
        self,
        song_features: dict[str, Any],
        predicted_popularity: float,
        model_version: str,
        db: Session | None = None,
    ) -> "Prediction":
        from src.domain.prediction import Prediction

        prediction = Prediction(
            user=self,
            song_features=song_features,
            predicted_popularity=predicted_popularity,
            model_version=model_version,
        )
        self.predictions.append(prediction)
        # TODO revise
        if db is not None:
            db.add(prediction)
            db.flush()
        return prediction
