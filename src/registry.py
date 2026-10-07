"""Registro de artefactos del sistema AutoML.

Guarda cada modelo entrenado como archivo .pkl junto con su metadata en
formato JSON dentro de un directorio versionado por timestamp. Tambien
registra las versiones de las librerias utilizadas por cada modelo.
"""

from __future__ import annotations

import importlib.metadata
import json
import math
import os
from datetime import datetime, timezone
from typing import Any, Dict, List

import joblib

# Mapea el nombre/clave de cada modelo a su libreria especifica adicional.
# scikit-learn, numpy y pandas se reportan siempre porque son la base del
# pipeline (preprocesamiento + wrappers de todos los modelos).
LIBRERIA_ESPECIFICA_POR_MODELO: Dict[str, str] = {
    "xgb": "xgboost",
    "lgbm": "lightgbm",
    "catb": "catboost",
}


def crear_directorio_corrida(output_dir: str) -> str:
    """Crea un directorio de salida unico con timestamp de la corrida.

    Args:
        output_dir: Directorio base de salida.

    Returns:
        Ruta del directorio creado (formato YYYY-MM-DD_HH-MM-SS).
    """
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")
    ruta = os.path.join(output_dir, timestamp)
    os.makedirs(ruta, exist_ok=True)
    print(f"[Registry] Directorio de corrida: {ruta}")
    return ruta


def obtener_versiones(nombre_modelo: str) -> Dict[str, str]:
    """Obtiene las versiones de las librerias relevantes para un modelo.

    Siempre incluye scikit-learn/numpy/pandas (base del pipeline) y, solo
    si corresponde, la libreria especifica del modelo (xgboost, lightgbm
    o catboost). Evita reportar librerias irrelevantes para un modelo
    (por ejemplo, no reporta xgboost para un GaussianNB).

    Args:
        nombre_modelo: Nombre/clave del modelo (ver construir_modelos).

    Returns:
        Diccionario {libreria: version}.
    """
    paquetes = ["scikit-learn", "numpy", "pandas"]
    especifica = LIBRERIA_ESPECIFICA_POR_MODELO.get(nombre_modelo)
    if especifica:
        paquetes.append(especifica)

    versiones: Dict[str, str] = {}
    for paquete in paquetes:
        try:
            versiones[paquete] = importlib.metadata.version(paquete)
        except importlib.metadata.PackageNotFoundError:
            versiones[paquete] = "no disponible"
    return versiones


def guardar_modelo(modelo: Any, nombre: str, directorio: str) -> str:
    """Serializa un modelo entrenado en formato .pkl.

    Args:
        modelo: Estimador ya entrenado.
        nombre: Nombre/clave del modelo.
        directorio: Directorio de la corrida.

    Returns:
        Ruta del archivo guardado.
    """
    ruta = os.path.join(directorio, f"{nombre}_model.pkl")
    joblib.dump(modelo, ruta)
    return ruta


def guardar_metadata(
    nombre: str,
    performance: Dict[str, float],
    hiperparametros: Dict[str, Any],
    directorio: str,
    hpo: Dict[str, Any] | None = None,
    parallelism: Dict[str, Any] | None = None,
    backtesting: Dict[str, Any] | None = None,
) -> str:
    """Escribe la metadata de un modelo en un archivo JSON.

    Args:
        nombre: Nombre del algoritmo.
        performance: Diccionario con auc_train, auc_test, decay, tiempo.
        hiperparametros: Configuracion de hiperparametros.
        directorio: Directorio de la corrida.
        hpo: Bloque HPO si el modelo fue optimizado (o None).
        parallelism: Bloque de paralelismo de la corrida (o None).
        backtesting: Bloque de backtesting si es el campeon (o None).

    Returns:
        Ruta del archivo JSON.
    """
    metadata = {
        "ml_name": nombre,
        "performance": performance,
        "hyperparameters": hiperparametros,
        "library_versions": obtener_versiones(nombre),
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
    }
    if hpo is not None:
        metadata["hpo"] = hpo
    if parallelism is not None:
        metadata["parallelism"] = parallelism
    if backtesting is not None:
        metadata["backtesting"] = backtesting

    def _sanear(objeto: Any) -> Any:
        """Convierte valores no serializables o invalidos (NaN/Inf) para JSON."""
        if isinstance(objeto, dict):
            return {k: _sanear(v) for k, v in objeto.items()}
        if isinstance(objeto, (list, tuple)):
            return [_sanear(v) for v in objeto]
        if isinstance(objeto, float):
            if math.isnan(objeto) or math.isinf(objeto):
                return None
            return objeto
        if isinstance(objeto, (int, str, bool)) or objeto is None:
            return objeto
        return str(objeto)

    ruta = os.path.join(directorio, f"{nombre}_metadata.json")
    with open(ruta, "w", encoding="utf-8") as archivo:
        json.dump(_sanear(metadata), archivo, indent=4, allow_nan=False)
    return ruta


def guardar_resumen(
    directorio: str,
    campeon: Dict[str, Any],
    resultados: List[Dict[str, Any]],
    parallelism: Dict[str, Any] | None = None,
    backtesting: Dict[str, Any] | None = None,
) -> str:
    """Guarda un resumen consolidado de la corrida.

    Incluye el detalle del umbral de decision optimo (innovacion en
    GetBestModel) para que quede como evidencia auditable en un archivo,
    no solo impreso en consola.

    Args:
        directorio: Directorio de la corrida.
        campeon: Diccionario del modelo campeon (o None si no hubo).
        resultados: Lista con los metadatos de todos los modelos.

    Returns:
        Ruta del archivo de resumen.
    """
    innovacion = None
    if campeon and "umbral_optimo" in campeon:
        innovacion = {
            "modelo": campeon["nombre"],
            "umbral_decision": round(campeon["umbral_optimo"]["umbral"], 4),
            "f1_en_umbral": round(campeon["umbral_optimo"]["f1"], 4),
            "tipo_score": campeon["umbral_optimo"].get("tipo_score", "probabilidad"),
            "descripcion": (
                "Umbral que maximiza el F1 en test, en vez del umbral por "
                "defecto de 0.5. Criterio de innovacion de GetBestModel."
            ),
        }

    resumen = {
        "champion": campeon["nombre"] if campeon else None,
        "razon_cambio_campeon": campeon.get("razon_cambio_campeon") if campeon else None,
        "innovacion_umbral_optimo": innovacion,
        "parallelism": parallelism,
        "backtesting_summary": {
            "avg_auc_backtest": backtesting.get("avg_auc_backtest"),
            "drift_alert": backtesting.get("drift_alert"),
            "olas_con_alerta": backtesting.get("olas_con_alerta", []),
        } if backtesting else None,
        "modelos": [
            {
                "nombre": r["nombre"],
                "auc_train": round(r["auc_train"], 4),
                "auc_test": round(r["auc_test"], 4),
                "decay_percent": round(r.get("decay_percent", 0.0), 4),
                "tiempo_seg": round(r["tiempo_seg"], 4),
                "hpo": r.get("hpo") is not None,
            }
            for r in resultados
        ],
    }
    ruta = os.path.join(directorio, "results_summary.json")
    with open(ruta, "w", encoding="utf-8") as archivo:
        json.dump(resumen, archivo, indent=4, allow_nan=False)
    return ruta