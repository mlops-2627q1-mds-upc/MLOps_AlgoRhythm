from contextlib import asynccontextmanager
from typing import Dict, Any
from fastapi import FastAPI, HTTPException, Depends, status, APIRouter, Query, Response
from sqlalchemy.orm import Session
import joblib
import pandas as pd
from pydantic import BaseModel, Field
from loguru import logger
import pandas as pd

from src.config import MODELS_DIR

from src.api.auth import get_current_user, get_admin_user
from src.database import get_db, init_db
from src.domain.user import User, UserRole
from src.domain import UserService
import os
import psutil

from prometheus_fastapi_instrumentator import Instrumentator, metrics
from prometheus_client import Counter, Histogram, Gauge
from src.repositories.user_repository import UserRepository
from src.repositories.prediction_repository import PredictionRepository
from src.api.security import hash_password, verify_password, create_access_token
from src.api.schemas import (
    TokenResponse,
    UserCreate,
    UserLogin,
    UserResponse,
    UserUpdate,
    SongFeatures,
    PredictionOutput,
    PredictionHistoryItem,
)
from src.domain.prediction_service import (
    PredictionService,
    UnknownGenreError,
)

# ------------------------------------------------------------------------------
# 1. Variables globales y carga del modelo
# ------------------------------------------------------------------------------
MODEL_PATH = MODELS_DIR / "random_forest.pkl"
model: Any = None

router = APIRouter(tags=["Users & Auth"])

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Gestiona el ciclo de vida de la aplicación.
    Carga el modelo de 543MB en memoria al arrancar para evitar relecturas por petición.
    """
    init_db()

    global model
    logger.info(f"Cargando modelo pesado desde: {MODEL_PATH}")
    if not MODEL_PATH.exists():
        logger.error(f"No se encontró el archivo del modelo en {MODEL_PATH}")
        raise FileNotFoundError(f"El archivo {MODEL_PATH} no existe. Ejecuta 'dvc pull' o entrena el modelo.")

    try:
        model = joblib.load(MODEL_PATH)
        logger.success("Modelo cargado exitosamente en memoria.")
    except Exception as e:
        logger.error(f"Error al cargar el modelo: {e}")
        raise e

    yield

    logger.info("Liberando recursos y apagando API...")
    model = None


# Inicialización de FastAPI
app = FastAPI(
    title="Spotify Song Popularity Prediction API",
    description="API para predecir la popularidad de una canción utilizando un modelo Random Forest.",
    version="1.0.0",
    lifespan=lifespan,
)

# --- Prometheus ---
Instrumentator().add(
    metrics.default(
        latency_lowr_buckets=(0.1, 0.5, 1.0, 2.0, 5.0, 10.0)
    )
).instrument(app).expose(app)

PREDICTIONS_TOTAL = Counter(
    "songpop_predictions_total",
    "Total number of predicitons",
)
PREDICTED_POPULARITY = Histogram(
    "songpop_predicted_popularity",
    "Distribution of predicted popularity (0-100)",
    buckets=[10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
)

_proceso = psutil.Process(os.getpid())

Gauge(
      "songpop_api_memory_bytes", "RAM used by API (bytes)"
).set_function(lambda: _proceso.memory_info().rss)

Gauge(
       "songpop_api_cpu_percent", "CPU used by API (%)"
).set_function(lambda: _proceso.cpu_percent(interval=None))

# ------------------------------------------------------------------------------
# 2. Esquema de entrada Pydantic (Un solo registro/canción)
# ------------------------------------------------------------------------------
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
    """Esquema de respuesta simple y directo."""
    predicted_popularity: float = Field(..., json_schema_extra={"example": 75.4}, description="Popularidad predicha para la canción")



# -------------- TEST AUTHORIZATION --------------

@router.post("/users", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
def create_user(payload: UserCreate, db: Session = Depends(get_db)):
    existing = UserRepository.get_user_by_username(db, payload.username)
    if existing:
        raise HTTPException(status_code=400, detail="Username already registered.")

    try:
        user = UserRepository.create_user(
            db=db,
            username=payload.username,
            hashed_password=hash_password(payload.password),
            role=UserRole.USER,
        )
        db.commit()
        db.refresh(user)
        return user
    except Exception as exc:
        db.rollback()
        raise HTTPException(status_code=500, detail="Could not create user.") from exc


@router.post("/auth/login", response_model=TokenResponse)
def sign_in(payload: UserLogin, db: Session = Depends(get_db)):
    user = UserRepository.get_user_by_username(db, payload.username)
    if not user or not verify_password(payload.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password.",
        )

    token = create_access_token(subject=user.get_id())
    return TokenResponse(access_token=token)


@router.patch("/users/{user_id}", response_model=UserResponse)
def update_user(
    user_id: int,
    payload: UserUpdate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    target_user = UserRepository.get_user_by_id(db, user_id)
    if not target_user:
        raise HTTPException(status_code=404, detail="User not found.")

    try:
        UserService.ensure_owner_or_admin(target_user, current_user)
        UserService.can_change_role(current_user, payload.role)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc

    if payload.username is not None and payload.username != target_user.username:
        if UserRepository.get_user_by_username(db, payload.username):
            raise HTTPException(status_code=400, detail="Username already registered.")
        target_user.username = payload.username

    if payload.password is not None:
        target_user.hashed_password = hash_password(payload.password)

    if payload.role is not None:
        target_user.role = payload.role

    try:
        UserRepository.update_user(db, target_user)
        db.commit()
        db.refresh(target_user)
        return target_user
    except Exception as exc:
        db.rollback()
        raise HTTPException(status_code=500, detail="Could not update user.") from exc


@router.delete("/users/{user_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_user(
    user_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    target_user = UserRepository.get_user_by_id(db, user_id)
    if not target_user:
        raise HTTPException(status_code=404, detail="User not found.")

    try:
        UserService.ensure_owner_or_admin(target_user, current_user)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc

    try:
        UserRepository.delete_user(db, target_user)
        db.commit()
        return None
    except Exception as exc:
        db.rollback()
        raise HTTPException(status_code=500, detail="Could not delete user.") from exc


# ------------------------------------------------------------------------------
# 3. Endpoints de la API
# ------------------------------------------------------------------------------
@app.get("/health", tags=["Health Check"])
def health_check() -> Dict[str, str]:
    """Verifica si la API está arriba y el modelo cargado correctamente."""
    if model is None:
        raise HTTPException(status_code=503, detail="El modelo aún no está listo o falló al cargar.")
    return {"status": "ok", "model_loaded": "true"}

@app.post("/users/{user_id}/songs")
def add_user_song(
    user_id: int,
    song: SongFeatures,
    predicted_popularity: float,
    model_version: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    target_user = UserRepository.get_user_by_id(db, user_id)
    if not target_user:
        raise HTTPException(status_code=404, detail="User not found.")

    try:
        UserService.add_prediction(
            user=target_user,
            song_features=song.model_dump(),
            predicted_popularity=predicted_popularity,
            model_version=model_version,
            authenticated_user_id=current_user.get_id(),
            db=db,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc

    db.commit()
    return {"status": "saved"}


@app.get(
    "/users/{user_id}/songs",
    response_model=list[PredictionHistoryItem],
    tags=["Users & Auth"],
)
def get_user_songs(
    user_id: int,
    response: Response,
    limit: int = Query(default=10, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Return a page of predictions belonging to the authenticated user."""
    if current_user.user_id != user_id:
        raise HTTPException(
            status_code=403,
            detail="You can only access your own predictions.",
        )

    response.headers["Cache-Control"] = "no-store"
    return PredictionRepository.get_predictions_by_user(
        db=db,
        user_id=current_user.user_id,
        limit=limit,
        offset=offset,
    )

@app.post(
    "/predict",
    response_model=PredictionOutput,
    tags=["Inferencia"],
)
def predict(features: SongFeatures) -> PredictionOutput:
    if model is None:
        raise HTTPException(
            status_code=500,
            detail="El modelo no se encuentra disponible.",
        )

    try:
        prediction = PredictionService.predict_popularity(
            model=model,
            features_dict=features.model_dump(),
        )

        PREDICTIONS_TOTAL.inc()
        PREDICTED_POPULARITY.observe(prediction)

        return PredictionOutput(
            predicted_popularity=round(prediction, 2)
        )

    except UnknownGenreError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.error(f"Prediction error: {exc}")

        raise HTTPException(
            status_code=500,
            detail=(
                "Error en el formato de datos o "
                f"en la inferencia: {exc}"
            ),
        ) from exc

app.include_router(router)