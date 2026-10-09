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

    Criterios (en orden, segun §7 de la P2):
      1. Se descartan modelos con decay > max_decay_percent (<=) o
         auc_test < min_auc_test.
      2. Si se provee bloque_backtesting con avg_decay_pct por candidato,
         se ordena por menor avg_decay_pct (mas estable temporalmente).
         Desempate: mayor avg_auc_backtest.
      3. Si el candidato con menor avg_decay_pct tiene drift severo
         (todas las olas superan drift_alert_threshold), se descarta y
         se selecciona el siguiente, registrando la razon del cambio.
      4. Sin datos de backtesting por candidato, se elige el mayor AUC test.
      5. (Innovacion) Se reporta el umbral de decision optimo del campeon.

    Args:
        resultados: Lista de diccionarios con nombre, modelo, auc_train,
            auc_test y opcionalmente bloque_backtesting propio.
        X_test: Matriz de test.
        y_test: Vector objetivo de test.
        max_decay_percent: Umbral maximo de decaimiento permitido (%).
        min_auc_test: AUC minimo en test para ser elegible.
        bloque_backtesting: Bloque del campeon preliminar (para compatibilidad).
        drift_alert_threshold: Umbral de drift severo en backtesting (pp).

    Returns:
        Diccionario del modelo campeon, o None si ninguno cumple los criterios.
    """
    candidatos = [
        {**r, "decay_percent": calcular_decay(r["auc_train"], r["auc_test"])}
        for r in resultados
        if calcular_decay(r["auc_train"], r["auc_test"]) <= max_decay_percent
        and r["auc_test"] >= min_auc_test
    ]

    # Propagar decay_percent a los registros originales para que registry lo use
    decay_map = {c["nombre"]: c["decay_percent"] for c in candidatos}
    for r in resultados:
        r["decay_percent"] = calcular_decay(r["auc_train"], r["auc_test"])

    if not candidatos:
        return None

    # Ordenar candidatos segun §7:
    # Si tienen bloque_backtesting propio → menor avg_decay_pct, desempate mayor avg_auc
    # Si no → mayor AUC test (comportamiento P1)
    # Candidatos sin backtesting (fallo) se tratan como avg_decay_pct=inf
    tiene_bt = any(c.get("bloque_backtesting") is not None for c in candidatos)
    if tiene_bt:
        def _sort_key(c):
            bt = c.get("bloque_backtesting") or {}
            avg_decay = bt.get("avg_decay_pct")
            avg_auc = bt.get("avg_auc_backtest")
            return (
                avg_decay if avg_decay is not None else float("inf"),
                -(avg_auc if avg_auc is not None else 0.0),
            )
        candidatos = sorted(candidatos, key=_sort_key)
    else:
        candidatos = sorted(candidatos, key=lambda c: c["auc_test"], reverse=True)

    # Excluir candidatos con drift severo (todas las olas alertan)
    razon_cambio = None
    campeon = None
    for i, candidato in enumerate(candidatos):
        bt = candidato.get("bloque_backtesting") or bloque_backtesting
        drift_severo = False
        if bt:
            drift_severo = bt.get("drift_severo", False)
        if drift_severo:
            siguiente = candidatos[i + 1]["nombre"] if i + 1 < len(candidatos) else "ninguno"
            razon_cambio = (
                f"Modelo '{candidato['nombre']}' descartado: drift severo en backtesting "
                f"(todas las olas superan {drift_alert_threshold}pp). "
                f"Se selecciona '{siguiente}' por mayor estabilidad temporal."
            )
            print(f"  [GetBestModel] {razon_cambio}")
            continue
        campeon = candidato
        break

    if campeon is None:
        # Todos tienen drift severo: elegir el de menor avg_decay_pct de todas formas
        campeon = candidatos[0]
        razon_cambio = "Todos los candidatos tienen drift severo; se elige el de menor decay promedio."

    campeon["umbral_optimo"] = umbral_optimo(campeon["modelo"], X_test, y_test)
    if razon_cambio:
        campeon["razon_cambio_campeon"] = razon_cambio
    return campeon