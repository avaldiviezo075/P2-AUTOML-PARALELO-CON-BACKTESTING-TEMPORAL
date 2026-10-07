"""Metricas y seleccion del modelo campeon (GetBestModel).

Calcula el AUC de train/test, el decaimiento (decay) relativo y aplica
los criterios de seleccion del campeon. Como criterio de innovacion se
incorpora el umbral de decision optimo (F1-maximo) para el modelo ganador.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import roc_auc_score, precision_recall_curve


def obtener_puntajes(modelo: Any, X: np.ndarray) -> tuple[np.ndarray, str]:
    """Obtiene puntajes continuos de un modelo para calcular metricas.

    Usa predict_proba cuando esta disponible; si el modelo no lo soporta
    (por ejemplo LinearSVC), usa decision_function. Se centraliza aqui
    para que TODAS las funciones que necesitan puntajes (AUC, umbral
    optimo) sean compatibles con cualquier modelo del catalogo.

    Args:
        modelo: Modelo ya entrenado.
        X: Matriz de features.

    Returns:
        Tupla (puntajes, tipo_score) donde tipo_score es "probabilidad"
        o "decision_function".
    """
    if hasattr(modelo, "predict_proba"):
        return modelo.predict_proba(X)[:, 1], "probabilidad"
    return modelo.decision_function(X), "decision_function"


def calcular_auc(modelo: Any, X: np.ndarray, y: np.ndarray) -> float:
    """Calcula el AUC-ROC de un modelo sobre un conjunto de datos.

    Soporta modelos con predict_proba y modelos con decision_function
    (por ejemplo LinearSVC).

    Args:
        modelo: Modelo ya entrenado.
        X: Matriz de features.
        y: Vector objetivo binario.

    Returns:
        Valor de AUC-ROC.
    """
    puntajes, _ = obtener_puntajes(modelo, X)
    return float(roc_auc_score(y, puntajes))


def calcular_decay(auc_train: float, auc_test: float) -> float:
    """Calcula el decaimiento relativo entre el AUC de train y el de test.

    decay = (auc_train - auc_test) / auc_train * 100

    Args:
        auc_train: AUC sobre el conjunto de entrenamiento.
        auc_test: AUC sobre el conjunto de test.

    Returns:
        Porcentaje de decaimiento (0 si auc_train es 0).
    """
    if auc_train == 0:
        return 0.0
    return ((auc_train - auc_test) / auc_train) * 100


def umbral_optimo(modelo: Any, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
    """Determina el umbral de decision que maximiza el F1 sobre la curva
    precision-recall (punto de maximo F1).

    Funciona con cualquier modelo del catalogo: si el modelo no expone
    predict_proba (por ejemplo LinearSVC), usa decision_function en su
    lugar (ver obtener_puntajes). El resultado indica que tipo de puntaje
    se utilizo para que el umbral se interprete correctamente.

    Args:
        modelo: Modelo entrenado.
        X: Matriz de features.
        y: Vector objetivo binario.

    Returns:
        Diccionario con ``umbral``, ``f1`` y ``tipo_score``.
    """
    puntajes, tipo_score = obtener_puntajes(modelo, X)
    precision, recall, umbrales = precision_recall_curve(y, puntajes)
    # El arreglo de umbrales tiene una entrada menos; se recorta precision/recall.
    f1 = 2 * (precision[:-1] * recall[:-1]) / (precision[:-1] + recall[:-1] + 1e-12)
    indice = int(np.argmax(f1))
    return {
        "umbral": float(umbrales[indice]),
        "f1": float(f1[indice]),
        "tipo_score": tipo_score,
    }


def GetBestModel(
    resultados: List[Dict[str, Any]],
    X_test: Any,
    y_test: Any,
    max_decay_percent: float,
    min_auc_test: float,
    bloque_backtesting: Dict[str, Any] | None = None,
    drift_alert_threshold: float = 5.0,
) -> Dict[str, Any]:
    """Selecciona el modelo campeon segun AUC de test, decaimiento y estabilidad.

    Criterios (en orden):
      1. Se descartan modelos con decay >= max_decay_percent o
         auc_test < min_auc_test.
      2. Si se provee bloque_backtesting, se descarta el modelo con mejor
         AUC test si todas sus olas superan drift_alert_threshold (drift
         severo), seleccionando el siguiente candidato mas estable.
      3. Entre los sobrevivientes se elige el de mayor AUC en test.
      4. (Innovacion) Se reporta el umbral de decision optimo del campeon.

    Args:
        resultados: Lista de diccionarios con nombre, modelo, auc_train, auc_test.
        X_test: Matriz de test.
        y_test: Vector objetivo de test.
        max_decay_percent: Umbral maximo de decaimiento permitido (%).
        min_auc_test: AUC minimo en test para ser elegible.
        bloque_backtesting: Resultado de ejecutar_backtesting() o None.
        drift_alert_threshold: Umbral de drift severo en backtesting (pp).

    Returns:
        Diccionario del modelo campeon, o None si ninguno cumple los criterios.
    """
    candidatos = [
        {**r, "decay_percent": calcular_decay(r["auc_train"], r["auc_test"])}
        for r in resultados
        if calcular_decay(r["auc_train"], r["auc_test"]) < max_decay_percent
        and r["auc_test"] >= min_auc_test
    ]

    # Propagar decay_percent a los registros originales para que registry lo use
    decay_map = {c["nombre"]: c["decay_percent"] for c in candidatos}
    for r in resultados:
        if r["nombre"] not in decay_map:
            r["decay_percent"] = calcular_decay(r["auc_train"], r["auc_test"])
        else:
            r["decay_percent"] = decay_map[r["nombre"]]

    if not candidatos:
        return None

    # Ordenar por AUC test descendente
    candidatos = sorted(candidatos, key=lambda r: r["auc_test"], reverse=True)

    # Verificar drift severo en backtesting para el mejor candidato
    razon_cambio = None
    if bloque_backtesting:
        waves = bloque_backtesting.get("waves", [])
        mejor = candidatos[0]
        drift_severo = len(waves) > 0 and all(
            w["decay_pct"] > drift_alert_threshold for w in waves
        )
        if drift_severo and len(candidatos) > 1:
            razon_cambio = (
                f"Modelo '{mejor['nombre']}' descartado: drift severo en backtesting "
                f"(todas las olas superan {drift_alert_threshold}pp). "
                f"Se selecciona '{candidatos[1]['nombre']}' por mayor estabilidad temporal."
            )
            print(f"  [GetBestModel] {razon_cambio}")
            campeon = candidatos[1]
        else:
            campeon = mejor
    else:
        campeon = candidatos[0]

    campeon["umbral_optimo"] = umbral_optimo(campeon["modelo"], X_test, y_test)
    if razon_cambio:
        campeon["razon_cambio_campeon"] = razon_cambio
    return campeon