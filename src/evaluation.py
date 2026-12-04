"""Metricas y seleccion del modelo campeon (GetBestModel).

Calcula el AUC de train/test, el decaimiento (decay) relativo y aplica
los criterios de seleccion del campeon. Como criterio de innovacion se
incorpora el umbral de decision optimo (F1-maximo) para el modelo ganador.

Parcial P3 (D4 - Metrica de negocio):
  Ganancia Esperada por Campana (GEC):
    GEC = recall * valor_cliente - (1 - precision) * costo_contacto

  Rol en GetBestModel: desempate cuando dos candidatos tienen el mismo
  avg_decay_pct en backtesting. Gana el de mayor GEC.
  Los valores se leen de config.yaml (bloque metrica_negocio).
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import roc_auc_score, precision_recall_curve, precision_score, recall_score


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


def calcular_ganancia_esperada(
    modelo: Any,
    X_test: Any,
    y_test: Any,
    umbral: float,
    valor_cliente: float = 500.0,
    costo_contacto: float = 50.0,
) -> float:
    """Calcula la Ganancia Esperada por Campana (GEC) con un umbral dado.

    GEC = recall * valor_cliente - (1 - precision) * costo_contacto

    Args:
        modelo: Modelo entrenado.
        X_test: Matriz de test.
        y_test: Vector objetivo binario.
        umbral: Umbral de decision (de umbral_optimo).
        valor_cliente: Ingreso esperado por cliente convertido.
        costo_contacto: Costo de contactar a un cliente que no compra.

    Returns:
        Ganancia esperada de la campana.
    """
    puntajes, _ = obtener_puntajes(modelo, X_test)
    y_pred = (puntajes >= umbral).astype(int)
    if y_pred.sum() == 0:
        return 0.0
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec  = float(recall_score(y_test, y_pred, zero_division=0))
    return rec * valor_cliente - (1.0 - prec) * costo_contacto


def GetBestModel(
    resultados: List[Dict[str, Any]],
    X_test: Any,
    y_test: Any,
    max_decay_percent: float,
    min_auc_test: float,
    bloque_backtesting: Dict[str, Any] | None = None,
    drift_alert_threshold: float = 5.0,
    config: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Selecciona el modelo campeon segun AUC de test, decaimiento y estabilidad.

    Criterios (en orden):
      1. Se descartan modelos con decay > max_decay_percent o auc_test < min_auc_test.
      2. Con backtesting: mayor avg_auc_backtest (mes fuera de tiempo).
         Desempate (P3 D4): mayor Ganancia Esperada por Campana (GEC).
         Proyecto Final (D8 actualizada): el decay deja de ordenar y queda como
         filtro del paso 1, como en el codigo de referencia del profesor
         (``if decay_pct < umbral`` y gana el mayor AUC).
      3. Drift severo descalifica al candidato; se registra razon_cambio.
      4. Sin backtesting: mayor AUC test.
      5. Se reporta umbral optimo y GEC del campeon.

    Args:
        resultados: Lista de diccionarios con nombre, modelo, auc_train, auc_test.
        X_test: Matriz de test.
        y_test: Vector objetivo de test.
        max_decay_percent: Umbral maximo de decaimiento permitido (%).
        min_auc_test: AUC minimo en test para ser elegible.
        bloque_backtesting: Bloque del campeon preliminar (compatibilidad P2).
        drift_alert_threshold: Umbral de drift severo en backtesting (pp).
        config: Configuracion del sistema (lee metrica_negocio si presente).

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

    # Leer parametros de metrica de negocio desde config
    mn_cfg = (config or {}).get("metrica_negocio", {})
    valor_cliente  = float(mn_cfg.get("valor_cliente",  500.0))
    costo_contacto = float(mn_cfg.get("costo_contacto",  50.0))

    # Pre-calcular umbral optimo y GEC para cada candidato
    for c in candidatos:
        umb = umbral_optimo(c["modelo"], X_test, y_test)
        c["_umbral_tmp"] = umb
        c["ganancia_esperada"] = calcular_ganancia_esperada(
            c["modelo"], X_test, y_test,
            umbral=umb["umbral"],
            valor_cliente=valor_cliente,
            costo_contacto=costo_contacto,
        )

    # Ordenar candidatos:
    # Con backtesting: mayor avg_auc_backtest, desempate mayor GEC (el decay ya filtro)
    # Sin backtesting: mayor AUC test
    tiene_bt = any(c.get("bloque_backtesting") is not None for c in candidatos)
    if tiene_bt:
        def _sort_key(c):
            bt = c.get("bloque_backtesting") or {}
            avg_auc   = bt.get("avg_auc_backtest")
            gec       = c.get("ganancia_esperada", 0.0)
            return (
                -(avg_auc if avg_auc is not None else 0.0),
                -gec,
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
                f"Se pasa al siguiente candidato del orden de seleccion ('{siguiente}')."
            )
            print(f"  [GetBestModel] {razon_cambio}")
            continue
        campeon = candidato
        break

    if campeon is None:
        # Todos tienen drift severo: elegir el de menor avg_decay_pct de todas formas (P2 §7)
        campeon = min(candidatos, key=lambda c: (c.get("bloque_backtesting") or {}).get("avg_decay_pct")
                      if (c.get("bloque_backtesting") or {}).get("avg_decay_pct") is not None
                      else float("inf"))
        razon_cambio = "Todos los candidatos tienen drift severo; se elige el de menor decay promedio."

    campeon["umbral_optimo"] = campeon.pop("_umbral_tmp")
    for c in candidatos:
        c.pop("_umbral_tmp", None)

    print(
        f"  [GetBestModel] GEC campeon '{campeon['nombre']}': "
        f"{campeon['ganancia_esperada']:.2f} "
        f"(valor_cliente={valor_cliente}, costo_contacto={costo_contacto})"
    )
    if razon_cambio:
        campeon["razon_cambio_campeon"] = razon_cambio
    return campeon