import pytest

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.database import Base, get_db
from src.api.main import app
from src.api.security import create_access_token
from src.domain.user import User, UserRole


# Isolated in-memory SQLite database.
SQLALCHEMY_DATABASE_URL = "sqlite:///:memory:"

test_engine = create_engine(
    SQLALCHEMY_DATABASE_URL,
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)

TestingSessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=test_engine,
)


def override_get_db():
    db = TestingSessionLocal()

    try:
        yield db
    finally:
        db.close()


client = TestClient(app)


@pytest.fixture(autouse=True)
def setup_database():
    previous_overrides = app.dependency_overrides.copy()

    app.dependency_overrides[get_db] = override_get_db

    try:
        Base.metadata.create_all(bind=test_engine)
        yield
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous_overrides)

        Base.metadata.drop_all(bind=test_engine)


# Helper: create a user in the isolated database.
def create_test_user(
    user_id: int = 1,
    username: str = "anna",
    role: UserRole = UserRole.USER,
):
    with TestingSessionLocal() as db:
        user = User(
            user_id=user_id,
            username=username,
            hashed_password="fakehash",
            role=role,
            stored_songs=[],
        )

        db.add(user)
        db.commit()


# Helper: generate authentication headers using a real JWT.
def auth_headers(user_id: int) -> dict[str, str]:
    token = create_access_token(str(user_id))

    return {
        "Authorization": f"Bearer {token}"
    }


# TEST 1: Public endpoint.
def test_public_endpoint():
    response = client.get("/public-endpoint")

    assert response.status_code == 200
    assert response.json() == {
        "message": "Welcome! Anyone can access this endpoint."
    }


# TEST 2: Signed-in endpoint without authentication.
def test_signed_in_endpoint_unauthorized():
    response = client.get("/signed-in-endpoint")

    assert response.status_code == 401


# TEST 3: Signed-in endpoint with valid JWT.
def test_signed_in_endpoint_success():
    create_test_user()

    response = client.get(
        "/signed-in-endpoint",
        headers=auth_headers(1),
    )

    assert response.status_code == 200
    assert "Hello anna" in response.json()["message"]


# TEST 4: Owner endpoint with incorrect user.
def test_owner_endpoint_forbidden():
    create_test_user()

    response = client.get(
        "/users/2/owner-endpoint",
        headers=auth_headers(1),
    )

    assert response.status_code == 403


# TEST 5: Owner endpoint with correct user.
def test_owner_endpoint_success():
    create_test_user()

    response = client.get(
        "/users/1/owner-endpoint",
        headers=auth_headers(1),
    )

    assert response.status_code == 200
    assert "You are the owner" in response.json()["message"]


# TEST 6: Admin endpoint with regular user.
def test_admin_endpoint_as_regular_user_forbidden():
    create_test_user(role=UserRole.USER)

    response = client.get(
        "/admin-endpoint",
        headers=auth_headers(1),
    )

    assert response.status_code == 403


# TEST 7: Admin endpoint with admin user.
def test_admin_endpoint_as_admin_success():
    create_test_user(
        user_id=99,
        role=UserRole.ADMIN,
    )

    response = client.get(
        "/admin-endpoint",
        headers=auth_headers(99),
    )

    assert response.status_code == 200
    assert "Hello anna" in response.json()["message"]