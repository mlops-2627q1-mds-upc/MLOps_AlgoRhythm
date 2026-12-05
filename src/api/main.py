from contextlib import asynccontextmanager
from typing import Dict, Any, List

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, status
from loguru import logger
import joblib
from sqlalchemy.orm import Session

from src.api.auth import get_admin_user, get_current_user
from src.api.schemas import (
    PredictionHistoryItem,
    PredictionOutput,
    SongFeatures,
    TokenResponse,
    UserCreate,
    UserLogin,
    UserResponse,
    UserUpdate,
)
from fastapi import Header
from src.api.security import create_access_token, hash_password, verify_password, decode_access_token
from src.config import MODELS_DIR
from src.database import get_db, init_db
from src.domain import UserService
from src.domain.user import User, UserRole
from src.repositories.user_repository import UserRepository
from src.domain.prediction_service import (
    InvalidPredictionInputError,
    ModelUnavailableError,
    PredictionService,
)

# ------------------------------------------------------------------------------
# 1. Variables globales y carga del modelo
# ------------------------------------------------------------------------------
MODEL_PATH = MODELS_DIR / "random_forest.pkl"
model: Any = None
model_version: str = "random_forest_v1"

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
        raise FileNotFoundError(
            f"El archivo {MODEL_PATH} no existe. Ejecuta 'dvc pull' o entrena el modelo."
        )

    try:
        model = joblib.load(MODEL_PATH)
        app.state.model = model
        app.state.model_version = model_version
        logger.success("Modelo cargado exitosamente en memoria.")
    except Exception as e:
        logger.error(f"Error al cargar el modelo: {e}")
        raise e

    yield

    logger.info("Liberando recursos y apagando API...")
    model = None
    app.state.model = None


# Inicialización de FastAPI
app = FastAPI(
    title="Spotify Song Popularity Prediction API",
    description="API para predecir la popularidad de una canción utilizando un modelo Random Forest.",
    version="1.0.0",
    lifespan=lifespan,
)


# -------------- USER & AUTH --------------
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


# ------------------------------------------------------------------------------
# 2. API endpoints
# ------------------------------------------------------------------------------
@app.get("/health", tags=["Health Check"])
def health_check() -> Dict[str, str]:
    """Verifica si la API está arriba y el modelo cargado correctamente."""
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="El modelo aún no está listo o falló al cargar.",
        )
    return {"status": "ok", "model_loaded": "true"}


@router.post("/predict", response_model=PredictionOutput, tags=["Predicciones"])
def predict_endpoint(
    features: SongFeatures,
    request: Request,
    save: bool = True,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> PredictionOutput:
    current_model = getattr(request.app.state, "model", None) or model
    current_version = getattr(request.app.state, "model_version", model_version)

    try:
        predicted_popularity, saved_prediction = PredictionService.run_prediction(
            model=current_model,
            model_version=current_version,
            features_dict=features.model_dump(),
            db=db,
            current_user=current_user,
            save_for_user=save,
        )
        if saved_prediction is not None:
            db.commit()
            db.refresh(saved_prediction)
    except ModelUnavailableError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except InvalidPredictionInputError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        db.rollback()
        logger.error(f"Error realizando la predicción: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error interno al procesar la predicción.",
        ) from exc

    return PredictionOutput(
        predicted_popularity=predicted_popularity,
        model_version=current_version,
        saved=saved_prediction is not None,
        prediction_id=saved_prediction.prediction_id if saved_prediction else None,
    )

@router.get(
    "/users/{user_id}/predictions",
    response_model=List[PredictionHistoryItem],
    tags=["Predicciones"],
)
def get_user_predictions(
    user_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> List[PredictionHistoryItem]:
    target_user = UserRepository.get_user_by_id(db, user_id)
    if not target_user:
        raise HTTPException(status_code=404, detail="User not found.")

    try:
        UserService.ensure_owner_or_admin(target_user, current_user)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    return PredictionService.get_user_predictions(db, user_id)


app.include_router(router)