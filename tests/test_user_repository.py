import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.api.security import hash_password
from src.database import Base
from src.domain.user import User, UserRole
from src.repositories.user_repository import UserRepository


test_engine = create_engine(
    "sqlite:///:memory:",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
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


def test_create_and_get_user_by_id_and_username(db_session):
    created = UserRepository.create_user(
        db=db_session,
        username="marta",
        hashed_password=hash_password("Password123!"),
        role=UserRole.USER,
    )
    db_session.commit()

    assert created.user_id is not None
    assert created.role == UserRole.USER

    by_id = UserRepository.get_user_by_id(db_session, created.user_id)
    by_username = UserRepository.get_user_by_username(db_session, "marta")

    assert by_id is not None
    assert by_id.username == "marta"
    assert by_username is not None
    assert by_username.user_id == created.user_id


def test_get_user_returns_none_when_not_found(db_session):
    assert UserRepository.get_user_by_id(db_session, 9999) is None
    assert UserRepository.get_user_by_username(db_session, "ghost") is None


def test_create_user_uses_flush_and_respects_rollback(db_session):
    UserRepository.create_user(
        db=db_session,
        username="temporary_user",
        hashed_password=hash_password("Password123!"),
    )

    assert UserRepository.get_user_by_username(db_session, "temporary_user") is not None

    db_session.rollback()

    assert UserRepository.get_user_by_username(db_session, "temporary_user") is None


def test_update_and_delete_user(db_session):
    user = UserRepository.create_user(
        db=db_session,
        username="initial_name",
        hashed_password=hash_password("Password123!"),
    )
    db_session.commit()

    user.username = "updated_name"
    UserRepository.update_user(db_session, user)
    db_session.commit()

    refreshed = UserRepository.get_user_by_id(db_session, user.user_id)
    assert refreshed is not None
    assert refreshed.username == "updated_name"

    UserRepository.delete_user(db_session, refreshed)
    db_session.commit()

    assert UserRepository.get_user_by_id(db_session, user.user_id) is None