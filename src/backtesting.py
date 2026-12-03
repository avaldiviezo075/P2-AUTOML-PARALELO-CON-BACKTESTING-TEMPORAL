"""Backtesting temporal para el sistema AutoML.

Evaluacion sin reentrenamiento. Proyecto Final: el modelo entrenado con
periodos_entrenamiento (p1..p5) se evalua sobre periodo_referencia (p6),
un mes que nunca vio (sin fuga de informacion), usando las mismas
transformaciones del preprocesamiento original (encoders y scaler ya
ajustados). El Gini de esa ola es la referencia del concept drift.

Genera backtesting_results.json con AUC, decay relativo y alerta de
drift por ola, y calcula avg_auc_backtest y avg_decay_pct globales.
"""

from __future__ import annotations

import glob
import json
import os
from typing import Any, Dict, List, Tuple

import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src.evaluation import calcular_auc


def _cargar_particiones(input_dir: str, config: Dict[str, Any]) -> Dict[str, pd.DataFrame]:
    """Carga las olas de backtesting: solo el mes de referencia (p6).

    Lee pN_extrac.csv del ``periodo_referencia`` de config; si falta, lo
    descarga del Drive del curso (src/drive.py).

    Args:
        input_dir: Directorio con los archivos pN_extrac.csv.
        config: Configuracion (periodo_referencia, drive_folder).

    Returns:
        Diccionario ordenado {nombre_archivo: DataFrame}.
    """
    from src.drive import asegurar_mes, ruta_mes

    periodos = config.get("periodos_backtesting") or [config.get("periodo_referencia", 6)]
    cfg = {"input_dir": input_dir, "drive_folder": config.get("drive_folder")}
    particiones = {}
    for p in periodos:
        ruta = asegurar_mes(cfg, p) if cfg["drive_folder"] else ruta_mes(cfg, p)
        particiones[os.path.basename(ruta)] = pd.read_csv(ruta)
    return particiones


def _preprocesar_ola(
    df_ola: pd.DataFrame,
    config: Dict[str, Any],
    encoders: Dict[str, LabelEncoder],
    escalador: StandardScaler,
    features: List[str],
) -> Tuple:
    """Preprocesa una particion de backtesting usando transformaciones ya ajustadas.

    Aplica las mismas transformaciones del preprocesamiento original sin
    reajustar ningun encoder ni scaler (transform, no fit_transform).
    Garantiza que la ola sea compatible con el modelo ya entrenado.

    Args:
        df_ola: DataFrame de la particion a evaluar.
        config: Configuracion del sistema.
        encoders: Encoders ajustados en el preprocesamiento original.
        escalador: StandardScaler ajustado en el preprocesamiento original.
        features: Lista de columnas en el mismo orden que el train original.

    Returns:
        Tupla (X_ola, y_ola).
    """
    columna_objetivo = config.get("columna_objetivo", "target")
    columnas_id = config.get("columnas_id", [])
    categoricas = config.get("columnas_categoricas", [])

    df = df_ola.drop(columns=[c for c in columnas_id if c in df_ola.columns], errors="ignore")
    df = df.copy()

    for col in df.columns:
        if col == columna_objetivo:
            continue
        if col in categoricas:
            df[col] = df[col].fillna("Otros").astype(str)
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    # Aplicar encoders ya ajustados (transform, no fit)
    for col, enc in encoders.items():
        if col not in df.columns:
            continue
        # Categoria no vista en el entrenamiento -> -1 (mismo criterio que antes,
        # con un diccionario en lugar de enc.transform fila por fila)
        mapa = {c: i for i, c in enumerate(enc.classes_)}
        df[col] = df[col].astype(str).map(mapa).fillna(-1).astype(int)

    y_ola = df[columna_objetivo].astype(int).values
    X_ola = df.drop(columns=[columna_objetivo])

    # Alinear columnas con el orden del train original
    X_ola = X_ola.reindex(columns=features, fill_value=0)

    # Aplicar scaler ya ajustado (transform, no fit)
    X_ola_esc = pd.DataFrame(escalador.transform(X_ola), columns=features)

    return X_ola_esc, y_ola


def ejecutar_backtesting_modelo(
    modelo: Any,
    nombre_modelo: str,
    input_dir: str,
    config: Dict[str, Any],
    encoders: Dict[str, Any],
    escalador: Any,
    features: List[str],
    auc_train_original: float,
) -> Dict[str, Any]:
    """Evalua un modelo ya entrenado sobre las particiones posteriores al corte.

    Parcial P3: sin reentrenamiento. El modelo se aplica directamente sobre
    cada particion p_(cutoff+1)..p_n usando las transformaciones del
    preprocesamiento original (encoders y scaler ya ajustados).
    Proyecto Final: la unica ola es el periodo_referencia (p6).

    Args:
        modelo: Estimador ya entrenado (no se modifica).
        nombre_modelo: Nombre del modelo en el catalogo.
        input_dir: Directorio con las particiones CSV.
        config: Configuracion del sistema.
        encoders: Encoders ajustados en el preprocesamiento original.
        escalador: StandardScaler ajustado en el preprocesamiento original.
        features: Columnas en el mismo orden que el train original.
        auc_train_original: AUC del modelo sobre X_train del pipeline principal.

    Returns:
        Bloque 'backtesting' con waves, avg_auc_backtest, avg_decay_pct
        y drift_alert (True si alguna ola supera el umbral).
    """
    cutoff = config.get("periodos_entrenamiento", [])
    drift_threshold = config.get("drift_alert_threshold", 5.0)

    particiones = _cargar_particiones(input_dir, config)
    ola_nombres = list(particiones.keys())
    waves: List[Dict[str, Any]] = []
    alertas: List[str] = []

    for nombre_ola in ola_nombres:
        df_ola = particiones[nombre_ola]

        try:
            X_ola, y_ola = _preprocesar_ola(df_ola, config, encoders, escalador, features)
        except Exception as e:
            print(f"  [Backtesting] {nombre_modelo} ola {nombre_ola} preprocesamiento fallo: {e}. Se omite.")
            continue

        try:
            auc_ola = float(calcular_auc(modelo, X_ola, y_ola))
        except Exception as e:
            print(f"  [Backtesting] {nombre_modelo} ola {nombre_ola} AUC fallo: {e}. Se omite.")
            continue

        decay_pct = round(
            (auc_train_original - auc_ola) / auc_train_original * 100, 4
        ) if auc_train_original else 0.0
        decay_pp = round((auc_train_original - auc_ola) * 100, 4)
        n_obs = len(df_ola)
        alerta = decay_pp > drift_threshold

        etiqueta = nombre_ola.replace("_extrac.csv", "").replace(".csv", "")
        wave = {
            "partition": etiqueta,
            "auc_train_ola": round(auc_train_original, 4),
            "auc": round(auc_ola, 4),
            "decay_pct": decay_pct,
            "n_obs": n_obs,
            "drift_alert": alerta,
        }
        waves.append(wave)

        estado = "⚠ ALERTA DRIFT" if alerta else "OK"
        print(
            f"  [{nombre_modelo}] {etiqueta}: "
            f"AUC_train={auc_train_original:.4f} AUC={auc_ola:.4f} "
            f"decay={decay_pct:.2f}% | {estado}"
        )

        if alerta:
            alertas.append(etiqueta)

    if not waves:
        return {
            "train_cutoff_partition": cutoff,
            "drift_alert_threshold": drift_threshold,
            "waves": [],
            "avg_auc_backtest": None,
            "avg_decay_pct": None,
            "drift_alert": False,
            "drift_severo": False,
            "olas_con_alerta": [],
        }

    avg_auc = round(sum(w["auc"] for w in waves) / len(waves), 4)
    avg_decay = round(sum(w["decay_pct"] for w in waves) / len(waves), 4)
    # drift_alert = alguna ola supera el umbral (§5.4)
    drift_alert = len(alertas) > 0
    # drift_severo = TODAS las olas superan el umbral (para GetBestModel §7)
    drift_severo = len(alertas) == len(waves)

    return {
        "train_cutoff_partition": cutoff,
        "drift_alert_threshold": drift_threshold,
        # Gini = 2*AUC - 1 en el mes de referencia: base del concept drift (enunciado 4.3)
        "gini_referencia": round(2 * avg_auc - 1, 4),
        "waves": waves,
        "avg_auc_backtest": avg_auc,
        "avg_decay_pct": avg_decay,
        "drift_alert": drift_alert,
        "drift_severo": drift_severo,
        "olas_con_alerta": alertas,
    }


def ejecutar_backtesting(
    modelo: Any,
    tipo_modelo: Any,
    input_dir: str,
    directorio_corrida: str,
    config: Dict[str, Any],
    nombre_modelo: str = "campeon",
    encoders: Dict[str, Any] | None = None,
    escalador: Any = None,
    features: List[str] | None = None,
    auc_train_original: float = 0.0,
) -> Dict[str, Any]:
    """Evalua el campeon sobre particiones futuras y guarda backtesting_results.json.

    Wrapper publico que llama a ejecutar_backtesting_modelo sin reentrenar
    el modelo (Parcial P3, seccion 3 y 6.1).

    Args:
        modelo: Estimador campeon ya entrenado.
        tipo_modelo: No se usa (compatibilidad con llamadas anteriores).
        input_dir: Directorio con las particiones CSV.
        directorio_corrida: Directorio de salida de la corrida actual.
        config: Configuracion del sistema.
        nombre_modelo: Nombre del modelo para los logs.
        encoders: Encoders ajustados en el preprocesamiento original.
        escalador: StandardScaler ajustado en el preprocesamiento original.
        features: Columnas en el mismo orden que el train original.
        auc_train_original: AUC del modelo sobre X_train del pipeline principal.

    Returns:
        Bloque 'backtesting' con waves, avg_auc_backtest y drift_alert.
    """
    print("\n" + "=" * 60)
    print("  BACKTESTING TEMPORAL (sin reentrenamiento)")
    print("=" * 60)

    bloque = ejecutar_backtesting_modelo(
        modelo, nombre_modelo, input_dir, config,
        encoders or {}, escalador, features or [], auc_train_original,
    )

    # Imprimir resumen al final (§5.4: "mostrarse en consola al finalizar")
    avg_auc = bloque.get("avg_auc_backtest")
    alertas = bloque.get("olas_con_alerta", [])
    if avg_auc is not None:
        print(f"\n[Backtesting] AUC promedio olas: {avg_auc:.4f}")
        print(f"[Backtesting] Decay promedio olas: {bloque['avg_decay_pct']:.2f}pp")
    if alertas:
        print(f"[Backtesting] ⚠ ALERTA DRIFT en: {', '.join(alertas)}")
    else:
        print("[Backtesting] Sin alertas de drift.")

    # Guardar backtesting_results.json
    ruta_json = os.path.join(directorio_corrida, "backtesting_results.json")
    with open(ruta_json, "w", encoding="utf-8") as f:
        json.dump(bloque, f, indent=4)
    print(f"[Backtesting] Resultados guardados en: {ruta_json}")

    return bloque
