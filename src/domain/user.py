import enum
from sqlalchemy import Column, Enum, Integer, String
from sqlalchemy.orm import relationship
from typing import Any

from src.database import Base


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

    def add_song(self, song: dict[str, Any]) -> None:
        """Add a song record to this user's saved-song collection.

        The calling service is responsible for checking ownership before it
        invokes this operation.
        """
        self.stored_songs.append(song)
