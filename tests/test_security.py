from datetime import timedelta

import jwt
import pytest

from src.api.security import (
    SECRET_KEY,
    ALGORITHM,
    hash_password,
    verify_password,
    create_access_token,
    decode_access_token,
)


def test_password_is_hashed():
    password = "TestPassword123!"
    hashed = hash_password(password)

    assert hashed != password


def test_correct_password_is_accepted():
    password = "TestPassword123!"
    hashed = hash_password(password)

    assert verify_password(password, hashed)


def test_incorrect_password_is_rejected():
    hashed = hash_password("TestPassword123!")

    assert not verify_password("wrong-password", hashed)


def test_valid_access_token():
    token = create_access_token("1")
    payload = decode_access_token(token)

    assert payload["sub"] == "1"
    assert "exp" in payload


def test_expired_access_token():
    token = create_access_token(
        "1",
        expires_delta=timedelta(seconds=-60),
    )

    with pytest.raises(jwt.ExpiredSignatureError):
        decode_access_token(token)


def test_invalid_token_signature():
    payload = decode_access_token(
        create_access_token("1")
    )

    token = jwt.encode(
        payload,
        "different-secret-key-only-for-testing",
        algorithm=ALGORITHM,
    )

    with pytest.raises(jwt.InvalidSignatureError):
        decode_access_token(token)


def test_token_without_expiration():
    token = jwt.encode(
        {"sub": "1"},
        SECRET_KEY,
        algorithm=ALGORITHM,
    )

    with pytest.raises(jwt.MissingRequiredClaimError):
        decode_access_token(token)


def test_token_without_subject():
    payload = decode_access_token(
        create_access_token("1")
    )

    token = jwt.encode(
        {"exp": payload["exp"]},
        SECRET_KEY,
        algorithm=ALGORITHM,
    )

    with pytest.raises(jwt.MissingRequiredClaimError):
        decode_access_token(token)


def test_malformed_token():
    with pytest.raises(jwt.InvalidTokenError):
        decode_access_token("invalid-token")