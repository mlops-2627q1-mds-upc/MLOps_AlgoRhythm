"""Shared configuration for the automated test suite."""
import os

# Configure an isolated database before importing application modules.
os.environ["DATABASE_URL"] = "sqlite:///:memory:"

# Use a dedicated JWT secret exclusively for automated tests.
os.environ["JWT_SECRET_KEY"] = (
    "algorythm-test-secret-key-only-for-automated-tests"
)