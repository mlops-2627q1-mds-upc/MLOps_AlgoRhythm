"""Integration tests for user management and JWT authentication."""

import pytest

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.api.main import app
from src.api.security import hash_password, verify_password
from src.database import Base, get_db
from src.domain.user import User, UserRole


# Isolated database for user management tests.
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

TEST_PASSWORD = "TestPassword123!"
NEW_PASSWORD = "NewPassword456!"


def override_get_db():
    with TestingSessionLocal() as db:
        yield db


@pytest.fixture
def client():
    previous_overrides = app.dependency_overrides.copy()

    app.dependency_overrides[get_db] = override_get_db

    try:
        Base.metadata.create_all(bind=test_engine)

        # Avoid loading the ML model for user management tests.
        yield TestClient(app)

    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous_overrides)

        Base.metadata.drop_all(bind=test_engine)


# ------------------------------------------------------------------
# Helper functions
# ------------------------------------------------------------------

def register_user(client, username="anna", password=TEST_PASSWORD):
    response = client.post(
        "/users",
        json={
            "username": username,
            "password": password,
        },
    )

    assert response.status_code == 201, response.text

    return response.json()


def login_user(client, username="anna", password=TEST_PASSWORD):
    response = client.post(
        "/auth/login",
        json={
            "username": username,
            "password": password,
        },
    )

    assert response.status_code == 200, response.text

    return response.json()["access_token"]


def auth_headers(token):
    return {"Authorization": f"Bearer {token}"}


def create_admin():
    with TestingSessionLocal() as db:
        admin = User(
            username="admin",
            hashed_password=hash_password(TEST_PASSWORD),
            role=UserRole.ADMIN,
            stored_songs=[],
        )

        db.add(admin)
        db.commit()


# ------------------------------------------------------------------
# User registration
# ------------------------------------------------------------------

def test_register_user_success(client):
    user = register_user(client)

    assert user["user_id"] > 0
    assert user["username"] == "anna"
    assert user["role"] == "USER"
    assert "password" not in user
    assert "hashed_password" not in user


def test_register_duplicate_username(client):
    register_user(client)

    response = client.post(
        "/users",
        json={
            "username": "anna",
            "password": TEST_PASSWORD,
        },
    )

    assert response.status_code == 400


def test_register_short_password(client):
    response = client.post(
        "/users",
        json={
            "username": "anna",
            "password": "123",
        },
    )

    assert response.status_code == 422


def test_registered_password_is_hashed(client):
    user = register_user(client)

    with TestingSessionLocal() as db:
        stored_user = db.get(User, user["user_id"])

        assert stored_user is not None
        assert stored_user.hashed_password != TEST_PASSWORD

        assert verify_password(
            TEST_PASSWORD,
            stored_user.hashed_password,
        )


# ------------------------------------------------------------------
# User login
# ------------------------------------------------------------------

def test_login_success(client):
    register_user(client)

    response = client.post(
        "/auth/login",
        json={
            "username": "anna",
            "password": TEST_PASSWORD,
        },
    )

    assert response.status_code == 200

    payload = response.json()

    assert payload["access_token"]
    assert payload["token_type"] == "bearer"

    protected_response = client.get(
        "/signed-in-endpoint",
        headers=auth_headers(payload["access_token"]),
    )

    assert protected_response.status_code == 200
    assert "Hello anna" in protected_response.json()["message"]


def test_login_incorrect_password(client):
    register_user(client)

    response = client.post(
        "/auth/login",
        json={
            "username": "anna",
            "password": "wrong-password",
        },
    )

    assert response.status_code == 401


def test_login_nonexistent_user(client):
    response = client.post(
        "/auth/login",
        json={
            "username": "unknown",
            "password": TEST_PASSWORD,
        },
    )

    assert response.status_code == 401


# ------------------------------------------------------------------
# User update
# ------------------------------------------------------------------

def test_owner_can_update_username(client):
    user = register_user(client)
    token = login_user(client)

    response = client.patch(
        f"/users/{user['user_id']}",
        json={"username": "anna_updated"},
        headers=auth_headers(token),
    )

    assert response.status_code == 200
    assert response.json()["username"] == "anna_updated"

    with TestingSessionLocal() as db:
        stored_user = db.get(User, user["user_id"])
        assert stored_user.username == "anna_updated"


def test_owner_can_update_password(client):
    user = register_user(client)
    token = login_user(client)

    response = client.patch(
        f"/users/{user['user_id']}",
        json={"password": NEW_PASSWORD},
        headers=auth_headers(token),
    )

    assert response.status_code == 200

    old_login = client.post(
        "/auth/login",
        json={
            "username": "anna",
            "password": TEST_PASSWORD,
        },
    )

    assert old_login.status_code == 401

    new_login = client.post(
        "/auth/login",
        json={
            "username": "anna",
            "password": NEW_PASSWORD,
        },
    )

    assert new_login.status_code == 200


def test_user_cannot_update_another_user(client):
    target = register_user(client, "anna")
    register_user(client, "bob")

    token = login_user(client, "bob")

    response = client.patch(
        f"/users/{target['user_id']}",
        json={"username": "modified"},
        headers=auth_headers(token),
    )

    assert response.status_code == 403

    with TestingSessionLocal() as db:
        assert db.get(User, target["user_id"]).username == "anna"


def test_user_cannot_escalate_privileges(client):
    user = register_user(client)
    token = login_user(client)

    response = client.patch(
        f"/users/{user['user_id']}",
        json={"role": "ADMIN"},
        headers=auth_headers(token),
    )

    assert response.status_code == 403

    with TestingSessionLocal() as db:
        assert db.get(User, user["user_id"]).role == UserRole.USER


def test_admin_can_update_another_user(client):
    user = register_user(client)

    create_admin()
    token = login_user(client, "admin")

    response = client.patch(
        f"/users/{user['user_id']}",
        json={"username": "updated_by_admin"},
        headers=auth_headers(token),
    )

    assert response.status_code == 200
    assert response.json()["username"] == "updated_by_admin"


def test_admin_can_change_user_role(client):
    user = register_user(client)

    create_admin()
    token = login_user(client, "admin")

    response = client.patch(
        f"/users/{user['user_id']}",
        json={"role": "ADMIN"},
        headers=auth_headers(token),
    )

    assert response.status_code == 200
    assert response.json()["role"] == "ADMIN"

    user_token = login_user(client, "anna")

    admin_response = client.get(
        "/admin-endpoint",
        headers=auth_headers(user_token),
    )

    assert admin_response.status_code == 200


def test_update_duplicate_username(client):
    user = register_user(client, "anna")
    register_user(client, "bob")

    token = login_user(client, "anna")

    response = client.patch(
        f"/users/{user['user_id']}",
        json={"username": "bob"},
        headers=auth_headers(token),
    )

    assert response.status_code == 400


def test_update_nonexistent_user(client):
    register_user(client)
    token = login_user(client)

    response = client.patch(
        "/users/99999",
        json={"username": "unknown"},
        headers=auth_headers(token),
    )

    assert response.status_code == 404


# ------------------------------------------------------------------
# User deletion
# ------------------------------------------------------------------

def test_user_cannot_delete_another_user(client):
    target = register_user(client, "anna")
    register_user(client, "bob")

    token = login_user(client, "bob")

    response = client.delete(
        f"/users/{target['user_id']}",
        headers=auth_headers(token),
    )

    assert response.status_code == 403

    with TestingSessionLocal() as db:
        assert db.get(User, target["user_id"]) is not None


def test_owner_can_delete_account(client):
    user = register_user(client)
    token = login_user(client)

    response = client.delete(
        f"/users/{user['user_id']}",
        headers=auth_headers(token),
    )

    assert response.status_code == 204
    assert response.content == b""

    with TestingSessionLocal() as db:
        assert db.get(User, user["user_id"]) is None


def test_admin_can_delete_another_user(client):
    user = register_user(client)

    create_admin()
    token = login_user(client, "admin")

    response = client.delete(
        f"/users/{user['user_id']}",
        headers=auth_headers(token),
    )

    assert response.status_code == 204

    with TestingSessionLocal() as db:
        assert db.get(User, user["user_id"]) is None


def test_delete_nonexistent_user(client):
    register_user(client)
    token = login_user(client)

    response = client.delete(
        "/users/99999",
        headers=auth_headers(token),
    )

    assert response.status_code == 404


def test_deleted_user_token_is_rejected(client):
    user = register_user(client)
    token = login_user(client)

    response = client.delete(
        f"/users/{user['user_id']}",
        headers=auth_headers(token),
    )

    assert response.status_code == 204

    protected_response = client.get(
        "/signed-in-endpoint",
        headers=auth_headers(token),
    )

    assert protected_response.status_code == 401