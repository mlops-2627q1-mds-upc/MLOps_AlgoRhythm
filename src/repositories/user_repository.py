from sqlalchemy.orm import Session

from src.domain.user import User, UserRole


class UserRepository:
    """Manage persistence operations for User entities."""

    @staticmethod
    def get_user_by_id(db: Session, user_id: int) -> User | None:
        return db.query(User).filter(User.user_id == user_id).first()

    @staticmethod
    def get_user_by_username(db: Session, username: str) -> User | None:
        return db.query(User).filter(User.username == username).first()

    @staticmethod
    def create_user(
        db: Session,
        username: str,
        hashed_password: str,
        role: UserRole = UserRole.USER,
    ) -> User:
        db_user = User(
            username=username,
            hashed_password=hashed_password,
            role=role,
        )
        db.add(db_user)
        db.flush()
        return db_user

    @staticmethod
    def update_user(db: Session, user: User) -> User:
        db.add(user)
        db.flush()
        return user

    @staticmethod
    def delete_user(db: Session, user: User) -> None:
        db.delete(user)
        db.flush()