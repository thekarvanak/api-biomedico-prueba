from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


BASE_DIR = Path(__file__).resolve().parent
MODEL_FILE = BASE_DIR / "modelo_equipo.joblib"
ENCODER_FILE = BASE_DIR / "encoder.joblib"
FEATURE_COLUMNS = [
    "horasUso",
    "edad",
    "temperatura",
    "vibracion",
    "mantenimientos",
    "errorSensor",
]


class EquipoInput(BaseModel):

    horasUso: int = Field(ge=100, le=8000)
    edad: int = Field(ge=1, le=15)
    temperatura: float = Field(ge=25.0, le=85.0)
    vibracion: float = Field(ge=0.10, le=1.20)
    mantenimientos: int = Field(ge=0, le=10)
    errorSensor: int = Field(ge=0, le=1)


class PrediccionRespuesta(BaseModel):

    clase: str
    probabilidad: float


def cargar_artifactos() -> tuple[object, object]:
    if not MODEL_FILE.exists() or not ENCODER_FILE.exists():
        raise RuntimeError(
            "No se encontraron los artefactos entrenados. "
            "Ejecuta primero generador.py y entrenar.py."
        )

    modelo = joblib.load(MODEL_FILE)
    encoder = joblib.load(ENCODER_FILE)
    return modelo, encoder


modelo, encoder = cargar_artifactos()
app = FastAPI(title="API Biomédica", version="1.0.0")


@app.get("/")
def raiz() -> dict[str, str]:

    return {
        "mensaje": "API de clasificación del estado de equipos biomédicos",
        "modelo": "Random Forest",
        "estado": "Activo",
    }


@app.post("/prediccion", response_model=PrediccionRespuesta)
def predecir_equipo(datos: EquipoInput) -> PrediccionRespuesta:
    try:
        entrada = pd.DataFrame([datos.model_dump()], columns=FEATURE_COLUMNS)
        prediccion_codificada = modelo.predict(entrada)[0]
        probabilidades = modelo.predict_proba(entrada)[0]

        indice_clase = int(prediccion_codificada)
        clase = encoder.inverse_transform([indice_clase])[0]
        probabilidad = float(probabilidades[indice_clase])

        return PrediccionRespuesta(clase=clase, probabilidad=round(probabilidad, 4))
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"No fue posible realizar la predicción: {exc}",
        ) from exc