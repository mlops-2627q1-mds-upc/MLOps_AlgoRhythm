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
    user_id: int
    prediction_id: int
    song_features: dict
    predicted_popularity: float = Field(ge=0, le=100)
    created_at: datetime
    model_version: str
    
class SongFeatures(BaseModel):
    """
    Esquema que define las variables de entrada requeridas para predecir
    la popularidad de una sola canción.
    Ajusta los nombres de las columnas a las características exactas de tu dataset.
    """
    danceability: float = Field(..., json_schema_extra={"example": 0.65}, description="Bailabilidad de la canción (0.0 a 1.0)")
    energy: float = Field(..., json_schema_extra={"example": 0.82}, description="Energía de la canción (0.0 a 1.0)")
    key: int = Field(..., json_schema_extra={"example": 5}, description="Tono de la canción (Pitch Class Notation)")
    loudness: float = Field(..., json_schema_extra={"example": -4.2}, description="Volumen general en dB")
    mode: int = Field(..., json_schema_extra={"example": 1}, description="Modalidad (1 = Mayor, 0 = Menor)")
    speechiness: float = Field(..., json_schema_extra={"example": 0.05}, description="Presencia de palabras habladas")
    acousticness: float = Field(..., json_schema_extra={"example": 0.12}, description="Acústica de la canción")
    instrumentalness: float = Field(..., json_schema_extra={"example": 0.001}, description="Probabilidad de que sea instrumental")
    liveness: float = Field(..., json_schema_extra={"example": 0.18}, description="Presencia de audiencia en vivo")
    valence: float = Field(..., json_schema_extra={"example": 0.55}, description="Positividad musical (0.0 a 1.0)")
    tempo: float = Field(..., json_schema_extra={"example": 122.0}, description="Tempo estimado en BPM")
    duration_ms: int = Field(..., json_schema_extra={"example": 210000}, description="Duración de la canción en milisegundos")
    explicit: int = Field(..., json_schema_extra={"example": 0}, description="1 si tiene contenido explícito, 0 en caso contrario")
    genre: str = Field(..., json_schema_extra={"example": "pop"}, description="Género musical de la canción")

    # Si tu dataset ya fue featurizado a columnas One-Hot u omitió variables de texto,
    # asegúrate de incluir las columnas exactamente como las espera X_train.


class PredictionOutput(BaseModel):
    """Esquema de respuesta de una predicción."""
    predicted_popularity: float = Field(..., json_schema_extra={"example": 75.4}, description="Popularidad predicha para la canción")
    model_version: str | None = None
    saved: bool = False
    prediction_id: int | None = None
