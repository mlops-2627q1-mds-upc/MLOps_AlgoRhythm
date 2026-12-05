from contextlib import asynccontextmanager
from typing import Dict, Any
from fastapi import FastAPI, HTTPException, Depends, status, APIRouter
from sqlalchemy.orm import Session
import joblib
import pandas as pd
from pydantic import BaseModel, Field
from loguru import logger

from src.config import MODELS_DIR

from src.api.auth import get_current_user, get_admin_user
from src.database import get_db, init_db
from src.domain.user import User, UserRole
from src.domain import UserService
from src.repositories.user_repository import UserRepository
from src.api.security import hash_password, verify_password, create_access_token
from src.api.schemas import (
    TokenResponse,
    UserCreate,
    UserLogin,
    UserResponse,
    UserUpdate,
    SongFeatures,
    PredictionOutput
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
        UserService.add_prediction(target_user, song.model_dump(), predicted_popularity, model_version, current_user.get_id())
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc

    db.commit()
    return {"status": "saved"}

@app.post("/predict", response_model=PredictionOutput, tags=["Inferencia"])
def predict(features: SongFeatures) -> PredictionOutput:
    if model is None:
        raise HTTPException(status_code=500, detail="El modelo no se encuentra disponible.")

    try:
        data_dict = features.model_dump()
        genre_val = data_dict.pop("genre")  # Extraemos el género para el one-hot encoding

        # Inicializar un diccionario con ceros para todas las columnas que el Random Forest espera
        input_data = {col: 0 for col in model.feature_names_in_}

        # Asignar los valores numéricos enviados por el usuario
        for key, val in data_dict.items():
            if key in input_data:
                input_data[key] = val

        # Activar la columna one-hot correspondiente al género recibido
        genre_column = f"genre_{genre_val}"
        if genre_column in input_data:
            input_data[genre_column] = 1

        # Crear el DataFrame de una sola fila con el orden exacto de características
        input_df = pd.DataFrame([input_data])

        # Realizar la inferencia
        prediction = model.predict(input_df)

        return PredictionOutput(predicted_popularity=round(float(prediction[0]), 2))

    except Exception as e:
        logger.error(f"Error realizando la predicción: {e}")
        raise HTTPException(
            status_code=400,
            detail=f"Error en el formato de datos o en la inferencia: {str(e)}"
        )

app.include_router(router)