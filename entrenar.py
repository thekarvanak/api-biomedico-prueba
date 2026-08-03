from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


BASE_DIR = Path(__file__).resolve().parent
DATASET_FILE = BASE_DIR / "dataset.csv"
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


def cargar_dataset(ruta_csv: Path) -> pd.DataFrame:
    if not ruta_csv.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo de entrada: {ruta_csv.name}. "
            "Primero ejecuta generador.py."
        )

    df = pd.read_csv(ruta_csv)
    columnas_esperadas = set(FEATURE_COLUMNS + ["clase"])
    columnas_actuales = set(df.columns)

    if columnas_actuales != columnas_esperadas:
        faltantes = sorted(columnas_esperadas - columnas_actuales)
        extras = sorted(columnas_actuales - columnas_esperadas)
        raise ValueError(
            "El dataset no tiene la estructura esperada. "
            f"Faltantes: {faltantes}. Extras: {extras}."
        )

    return df


def entrenar_modelo(df: pd.DataFrame) -> tuple[RandomForestClassifier, LabelEncoder, dict[str, float | str | list[list[int]]]]:
    X = df[FEATURE_COLUMNS]
    y = df["clase"]

    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=0.2,
        random_state=42,
        stratify=y_encoded,
    )

    modelo = RandomForestClassifier(
        n_estimators=250,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
    )
    modelo.fit(X_train, y_train)

    y_pred = modelo.predict(X_test)

    metricas: dict[str, float | str | list[list[int]]] = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "recall": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "f1": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(
            y_test,
            y_pred,
            target_names=encoder.classes_,
            zero_division=0,
        ),
    }

    return modelo, encoder, metricas


def mostrar_metricas(metricas: dict[str, float | str | list[list[int]]]) -> None:
    print(f"Accuracy: {metricas['accuracy']:.4f}")
    print(f"Precision: {metricas['precision']:.4f}")
    print(f"Recall: {metricas['recall']:.4f}")
    print(f"F1 Score: {metricas['f1']:.4f}")
    print("Matriz de confusión:")
    print(metricas["confusion_matrix"])
    print("Classification Report:")
    print(metricas["classification_report"])


def guardar_artifactos(modelo: RandomForestClassifier, encoder: LabelEncoder) -> None:
    joblib.dump(modelo, MODEL_FILE)
    joblib.dump(encoder, ENCODER_FILE)
    print(f"Modelo guardado en: {MODEL_FILE}")
    print(f"Encoder guardado en: {ENCODER_FILE}")


def main() -> None:
    try:
        df = cargar_dataset(DATASET_FILE)
        modelo, encoder, metricas = entrenar_modelo(df)
        mostrar_metricas(metricas)
        guardar_artifactos(modelo, encoder)
    except Exception as exc:
        print(f"Error durante el entrenamiento: {exc}")
        raise


if __name__ == "__main__":
    main()