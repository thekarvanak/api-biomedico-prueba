from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_FILE = BASE_DIR / "dataset.csv"
RANDOM_SEED = 42
N_REGISTROS = 4000


def generar_variables_sinteticas(num_registros: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    horas_uso = rng.integers(100, 8001, size=num_registros)
    edad = rng.integers(1, 16, size=num_registros)
    temperatura = rng.uniform(25.0, 85.0, size=num_registros)
    vibracion = rng.uniform(0.10, 1.20, size=num_registros)
    mantenimientos = rng.integers(0, 11, size=num_registros)
    error_sensor = rng.integers(0, 2, size=num_registros)

    return pd.DataFrame(
        {
            "horasUso": horas_uso,
            "edad": edad,
            "temperatura": np.round(temperatura, 2),
            "vibracion": np.round(vibracion, 2),
            "mantenimientos": mantenimientos,
            "errorSensor": error_sensor,
        }
    )


def asignar_clase(df: pd.DataFrame, seed: int, ruido: float = 0.05) -> pd.Series:
    rng = np.random.default_rng(seed)

    horas_norm = (df["horasUso"] - 100) / (8000 - 100)
    edad_norm = (df["edad"] - 1) / (15 - 1)
    temp_norm = (df["temperatura"] - 25) / (85 - 25)
    vib_norm = (df["vibracion"] - 0.10) / (1.20 - 0.10)
    mant_norm = df["mantenimientos"] / 10

    score = (
        0.24 * horas_norm
        + 0.16 * edad_norm
        + 0.18 * temp_norm
        + 0.22 * vib_norm
        + 0.10 * mant_norm
        + 0.18 * df["errorSensor"]
    )

    etiquetas = np.where(
        score < 0.34,
        "Operativo",
        np.where(score < 0.68, "Requiere mantenimiento", "Fuera de servicio"),
    )

    # Se introduce ruido leve para simular errores de operación y casos reales.
    mascara_ruido = rng.random(len(df)) < ruido
    clases_posibles = np.array(
        ["Operativo", "Requiere mantenimiento", "Fuera de servicio"]
    )
    etiquetas[mascara_ruido] = rng.choice(clases_posibles, size=mascara_ruido.sum())

    return pd.Series(etiquetas, name="clase")


def generar_dataset() -> pd.DataFrame:
    datos = generar_variables_sinteticas(N_REGISTROS, RANDOM_SEED)
    datos["clase"] = asignar_clase(datos, RANDOM_SEED)
    return datos[
        [
            "horasUso",
            "edad",
            "temperatura",
            "vibracion",
            "mantenimientos",
            "errorSensor",
            "clase",
        ]
    ]


def main() -> None:
    dataset = generar_dataset()
    dataset.to_csv(OUTPUT_FILE, index=False)
    print(f"Dataset generado en: {OUTPUT_FILE}")
    print(f"Filas generadas: {len(dataset)}")
    print(dataset["clase"].value_counts().to_string())


if __name__ == "__main__":
    main()