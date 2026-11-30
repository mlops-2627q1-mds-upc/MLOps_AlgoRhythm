from contextlib import asynccontextmanager
from typing import Dict, Any
from fastapi import FastAPI, HTTPException, Depends
from sqlalchemy.orm import Session
import joblib
from pydantic import BaseModel, Field
from loguru import logger
import pandas as pd

from src.config import MODELS_DIR

from src.api.auth import get_current_user, get_admin_user
from src.database import get_db
from src.domain.user import User
from src.domain import UserService
import os
import psutil

from prometheus_fastapi_instrumentator import Instrumentator
from prometheus_client import Counter, Histogram, Gauge
# ------------------------------------------------------------------------------
# 1. Variables globales y carga del modelo
# ------------------------------------------------------------------------------
MODEL_PATH = MODELS_DIR / "random_forest.pkl"
model: Any = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Gestiona el ciclo de vida de la aplicación.
    Carga el modelo de 543MB en memoria al arrancar para evitar relecturas por petición.
    """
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
Instrumentator().instrument(app).expose(app)  # create /metrics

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

@app.get("/public-endpoint")
def function_public_endpoint():
    return {"message": "Welcome! Anyone can access this endpoint."}

@app.get("/signed-in-endpoint")
def function_signed_endpoint(current_user: User = Depends(get_current_user)):
    return {
        "message": f"Hello {current_user.username}! You have access to this signed endpoint.",
        "user_role": current_user.role
    }

@app.get("/users/{user_id}/owner-endpoint")
def function_owner_endpoint(user_id: int, current_user: User = Depends(get_current_user)):
    # logic done in userService
    return None

@app.get("/admin-endpoint")
def function_admin_endpoint(current_user: User = Depends(get_admin_user)):
    return {
        "message": f"Hello {current_user.username}! You have access to this admin endpoint.",
        "user_role": current_user.role
    }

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
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    target_user = db.query(User).filter(User.user_id == user_id).first()
    if not target_user:
        raise HTTPException(status_code=404, detail="User not found.")

    try:
        UserService.add_song(target_user, song.model_dump(), current_user.get_id())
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
        if genre_column not in input_data:
            raise HTTPException(status_code=422, detail=f"Unknown genre: {genre_val}")
        input_data[genre_column] = 1
        #if genre_column in input_data:
         #   input_data[genre_column] = 1

        # Crear el DataFrame de una sola fila con el orden exacto de características
        input_df = pd.DataFrame([input_data])

        # Realizar la inferencia
        prediction = model.predict(input_df)

        PREDICTIONS_TOTAL.inc()
        PREDICTED_POPULARITY.observe(float(prediction[0]))

        return PredictionOutput(predicted_popularity=round(float(prediction[0]), 2))

    except Exception as e:
        logger.error(f"Error realizando la predicción: {e}")
        raise HTTPException(
            status_code=500, 
            detail=f"Error en el formato de datos o en la inferencia: {str(e)}"
        )