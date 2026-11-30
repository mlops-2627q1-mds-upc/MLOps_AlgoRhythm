from datetime import datetime
from pydantic import BaseModel, ConfigDict, Field
from src.domain.user import UserRole

class UserCreate(BaseModel):
    username: str = Field(..., min_length=3, max_length=50)
    password: str = Field(..., min_length=8)


class UserLogin(BaseModel):
    username: str
    password: str

class UserUpdate(BaseModel):
    username: str | None = Field(default=None, min_length=3, max_length=50)
    password: str | None = Field(default=None, min_length=8)
    role: UserRole | None = None


class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    user_id: int
    username: str
    role: UserRole


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"

class PredictionHistoryItem(BaseModel):
    """A historical prediction belonging to the authenticated user."""

    model_config = ConfigDict(from_attributes=True)

    prediction_id: int
    song_features: dict
    predicted_popularity: float = Field(ge=0, le=100)
    created_at: datetime
    model_version: str
