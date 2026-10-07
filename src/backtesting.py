"""Backtesting temporal walk-forward para el sistema AutoML.

Entrena el modelo campeon sobre las particiones p1..p_n (cutoff) con su
propio preprocesamiento y evalua la estabilidad mes a mes sobre las olas
p_(n+1)..p_m. Genera backtesting_results.json con AUC, decay y alerta de
drift por ola.
"""

from __future__ import annotations

import glob
import json
import os
from typing import Any, Dict, List

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src.evaluation import calcular_auc


def _cargar_particiones(input_dir: str) -> Dict[str, pd.DataFrame]:
    """Carga todas las particiones CSV ordenadas por p_fecinformacion.

    Args:
        input_dir: Directorio con los archivos CSV de particiones.

    Returns:
        Diccionario ordenado {nombre_archivo: DataFrame}.
    """
    rutas = sorted(glob.glob(os.path.join(input_dir, "*.csv")))
    if not rutas:
        raise FileNotFoundError(f"No se encontraron CSV en {input_dir}")
    particiones = {}
    for ruta in rutas:
        df = pd.read_csv(ruta)
        particiones[os.path.basename(ruta)] = df
    # Ordenar por la fecha de la primera fila de p_fecinformacion
    particiones = dict(
        sorted(particiones.items(), key=lambda x: x[1]["p_fecinformacion"].iloc[0])
    )
    return particiones


def _preprocesar_backtesting(
    df_train: pd.DataFrame,
    df_ola: pd.DataFrame,
    config: Dict[str, Any],
) -> tuple:
    """Preprocesa train y ola de backtesting con fit solo en train.

    Replica la logica de preprocessing.py pero ajustando scaler/encoders
    exclusivamente sobre los datos de entrenamiento del backtesting.

    Args:
        df_train: DataFrame de entrenamiento (p1..p_n).
        df_ola: DataFrame de la ola a evaluar.
        config: Configuracion del sistema.

    Returns:
        Tupla (X_train, y_train, X_ola, y_ola).
    """
    columna_objetivo = config.get("columna_objetivo", "target")
    columnas_id = config.get("columnas_id", [])
    categoricas = config.get("columnas_categoricas", [])

    def _limpiar(df: pd.DataFrame) -> pd.DataFrame:
        df = df.drop(columns=[c for c in columnas_id if c in df.columns], errors="ignore")
        df = df.copy()
        for col in df.columns:
            if col in categoricas:
                df[col] = df[col].fillna("Otros").astype(str)
            else:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
        return df

    df_train = _limpiar(df_train)
    df_ola = _limpiar(df_ola)

    # Encoders ajustados solo en train
    encoders: Dict[str, LabelEncoder] = {}
    for col in categoricas:
        if col not in df_train.columns:
            continue
        enc = LabelEncoder()
        df_train[col] = enc.fit_transform(df_train[col].astype(str))
        encoders[col] = enc
        if col in df_ola.columns:
            df_ola[col] = df_ola[col].astype(str).map(
                lambda x, enc=enc: enc.transform([x])[0]
                if x in enc.classes_ else -1
            )

    y_train = df_train[columna_objetivo].astype(int).values
    X_train = df_train.drop(columns=[columna_objetivo])
    y_ola = df_ola[columna_objetivo].astype(int).values
    X_ola = df_ola.drop(columns=[columna_objetivo])

    # Alinear columnas
    cols = X_train.columns
    X_ola = X_ola.reindex(columns=cols, fill_value=0)

    # Scaler ajustado solo en train
    scaler = StandardScaler()
    X_train_esc = pd.DataFrame(scaler.fit_transform(X_train), columns=cols)
    X_ola_esc = pd.DataFrame(scaler.transform(X_ola), columns=cols)

    return X_train_esc, y_train, X_ola_esc, y_ola


def ejecutar_backtesting(
    modelo: Any,
    tipo_modelo: Any,
    input_dir: str,
    directorio_corrida: str,
    config: Dict[str, Any],
) -> Dict[str, Any]:
    """Ejecuta el backtesting walk-forward sobre las olas temporales.

    Entrena una instancia fresca del modelo campeon sobre p1..p_cutoff
    y evalua sobre cada ola posterior. Guarda backtesting_results.json.

    Args:
        modelo: Estimador campeon ya entrenado (para clonar su configuracion).
        tipo_modelo: Clase del estimador para instanciar una copia fresca.
        input_dir: Directorio con las particiones CSV.
        directorio_corrida: Directorio de salida de la corrida actual.
        config: Configuracion del sistema.

    Returns:
        Bloque 'backtesting' con waves, avg_auc_backtest y drift_alert.
    """
    cutoff = config.get("backtest_train_cutoff", 6)
    drift_threshold = config.get("drift_alert_threshold", 5.0)
    seed = config.get("random_seed", 42)

    print("\n" + "=" * 60)
    print("  BACKTESTING TEMPORAL (walk-forward)")
    print("=" * 60)

    particiones = _cargar_particiones(input_dir)
    nombres = list(particiones.keys())

    if len(nombres) <= cutoff:
        raise ValueError(
            f"Se necesitan mas de {cutoff} particiones para backtesting. "
            f"Solo hay {len(nombres)}."
        )

    # Entrenamiento sobre p1..p_cutoff
    df_train = pd.concat(
        [particiones[n] for n in nombres[:cutoff]], ignore_index=True
    )
    print(f"[Backtesting] Entrenamiento: {nombres[0]} a {nombres[cutoff-1]} ({len(df_train)} filas)")

    # Clonar modelo con mismos hiperparametros pero sin entrenar
    params = modelo.get_params() if hasattr(modelo, "get_params") else {}
    # Remover params que no acepta el constructor directamente en algunos modelos
    try:
        modelo_bt = tipo_modelo(**{k: v for k, v in params.items()})
    except Exception:
        modelo_bt = tipo_modelo()

    # Preprocesar y entrenar
    ola_nombres = nombres[cutoff:]
    df_primera_ola = particiones[ola_nombres[0]]
    X_train_bt, y_train_bt, _, _ = _preprocesar_backtesting(df_train, df_primera_ola, config)
    modelo_bt.fit(X_train_bt, y_train_bt)
    auc_train_bt = float(calcular_auc(modelo_bt, X_train_bt, y_train_bt))
    print(f"[Backtesting] AUC entrenamiento backtesting: {auc_train_bt:.4f}")

    # Evaluar olas
    waves: List[Dict[str, Any]] = []
    alertas: List[str] = []

    for nombre_ola in ola_nombres:
        df_ola = particiones[nombre_ola]
        _, _, X_ola, y_ola = _preprocesar_backtesting(df_train, df_ola, config)

        auc_ola = float(calcular_auc(modelo_bt, X_ola, y_ola))
        decay_ola = round((auc_train_bt - auc_ola) / auc_train_bt * 100, 4)
        n_obs = len(df_ola)
        alerta = decay_ola > drift_threshold

        etiqueta = nombre_ola.replace("_extrac.csv", "").replace(".csv", "")
        wave = {
            "partition": etiqueta,
            "auc": round(auc_ola, 4),
            "decay_pct": decay_ola,
            "n_obs": n_obs,
            "drift_alert": alerta,
        }
        waves.append(wave)

        estado = "⚠ ALERTA DRIFT" if alerta else "OK"
        print(f"  {etiqueta}: AUC={auc_ola:.4f} | decay={decay_ola:.2f}% | {estado}")

        if alerta:
            alertas.append(etiqueta)

    avg_auc = round(sum(w["auc"] for w in waves) / len(waves), 4)
    drift_global = len(alertas) == len(waves)  # drift severo = todas las olas alertan

    bloque = {
        "train_cutoff_partition": cutoff,
        "drift_alert_threshold": drift_threshold,
        "auc_train_backtesting": round(auc_train_bt, 4),
        "waves": waves,
        "avg_auc_backtest": avg_auc,
        "drift_alert": drift_global,
        "olas_con_alerta": alertas,
    }

    # Guardar backtesting_results.json
    ruta_json = os.path.join(directorio_corrida, "backtesting_results.json")
    with open(ruta_json, "w", encoding="utf-8") as f:
        json.dump(bloque, f, indent=4)

    print(f"\n[Backtesting] AUC promedio olas: {avg_auc:.4f}")
    if alertas:
        print(f"[Backtesting] ⚠ ALERTA DRIFT en: {', '.join(alertas)}")
    else:
        print("[Backtesting] Sin alertas de drift.")
    print(f"[Backtesting] Resultados guardados en: {ruta_json}")

    return bloque
