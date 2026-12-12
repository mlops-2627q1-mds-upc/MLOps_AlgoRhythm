"""Operations that coordinate user behavior and ownership checks."""

from typing import Any
from sqlalchemy.orm import Session

from src.domain.user import User, UserRole
from src.domain.prediction import Prediction



class UserService:
    """Coordinate user operations (the ``System`` lifeline in the UML)."""

    @staticmethod
    def ensure_owner(target_user: User, actor_id: int | str) -> None:
        """Raise a PermissionError if the actor is not the owner of the target user."""
        if str(actor_id) != target_user.get_id():
            raise PermissionError("A user can only access or modify their own account.")
        
    @staticmethod
    def ensure_owner_or_admin(target_user: User, actor: User) -> None:
        if not actor.is_admin() and str(actor.get_id()) != target_user.get_id():
            raise PermissionError("A user can only access or modify their own account.")

    @staticmethod
    def can_change_role(actor: User, new_role: UserRole | None) -> None:
        if new_role is not None and not actor.is_admin():
            raise PermissionError("Only admins can change user roles.")

    @staticmethod
    def add_prediction(
            user: User,
            song_features: dict[str, Any],
            predicted_popularity: float,
            model_version: str,
            authenticated_user_id: int | str,
            db: Session | None = None,
    ) -> Prediction:
        """Check that the caller owns the account, then attach a prediction."""
        UserService.ensure_owner(user, authenticated_user_id)

        return user.add_prediction(
            song_features=song_features,
            predicted_popularity=predicted_popularity,
            model_version=model_version,
            db=db,
        )
