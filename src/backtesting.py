"""Backtesting temporal walk-forward para el sistema AutoML.

Implementa un expanding walk-forward: por cada ola T, el modelo se
reentrena con todas las particiones p1..p_(cutoff+T-1) y se evalua
sobre la particion p_(cutoff+T). Esto cumple el texto de la P2 (§5.1):
'el modelo se entrena sobre todos los datos disponibles hasta el mes T
y se evalua sobre el mes T+1'.

Genera backtesting_results.json con AUC, decay absoluto y alerta de
drift por ola, y calcula avg_auc_backtest y avg_decay_pct globales.
"""

from __future__ import annotations

import glob
import json
import os
from typing import Any, Dict, List, Tuple

import pandas as pd
from sklearn.base import clone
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
    sample_fraction: float = 1.0,
    seed: int = 42,
) -> Tuple:
    """Preprocesa train y ola de backtesting con fit solo en train.

    Replica la logica de preprocessing.py ajustando scaler/encoders
    exclusivamente sobre los datos de entrenamiento del backtesting,
    sin fuga de informacion futura. Aplica sample_fraction al train
    para mantener coherencia con el pipeline principal; la ola se
    evalua siempre completa (n_obs real).

    Args:
        df_train: DataFrame de entrenamiento (p1..p_T).
        df_ola: DataFrame de la ola a evaluar (p_(T+1)).
        config: Configuracion del sistema.
        sample_fraction: Fraccion de filas a usar en el train.
        seed: Semilla para el muestreo estratificado.

    Returns:
        Tupla (X_train, y_train, X_ola, y_ola).
    """
    columna_objetivo = config.get("columna_objetivo", "target")
    columnas_id = config.get("columnas_id", [])
    categoricas = config.get("columnas_categoricas", [])

    def _limpiar(df: pd.DataFrame) -> pd.DataFrame:
        """Elimina columnas id, imputa nulos y codifica tipos.

        Args:
            df: DataFrame a limpiar.

        Returns:
            DataFrame limpio listo para encoding.
        """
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

    # Muestreo estratificado del train (coherencia con pipeline principal)
    if 0.0 < sample_fraction < 1.0:
        df_train = df_train.groupby(columna_objetivo, group_keys=False).apply(
            lambda g: g.sample(frac=sample_fraction, random_state=seed)
        ).reset_index(drop=True)

    # Encoders ajustados solo en train
    for col in categoricas:
        if col not in df_train.columns:
            continue
        enc = LabelEncoder()
        df_train[col] = enc.fit_transform(df_train[col].astype(str))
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


def _clonar_modelo(modelo: Any) -> Any:
    """Clona un estimador sin entrenar usando sklearn.base.clone.

    Args:
        modelo: Estimador ya entrenado del que se quiere una copia fresca.

    Returns:
        Estimador nuevo con los mismos hiperparametros pero sin entrenar.
    """
    try:
        return clone(modelo)
    except Exception:
        return type(modelo)(**modelo.get_params())


def ejecutar_backtesting_modelo(
    modelo: Any,
    nombre_modelo: str,
    input_dir: str,
    config: Dict[str, Any],
) -> Dict[str, Any]:
    """Ejecuta el backtesting expanding walk-forward para un modelo.

    Por cada ola T (desde cutoff+1 hasta el ultimo mes disponible):
      - Entrena una copia fresca del modelo con p1..p_(cutoff+T-1).
      - Evalua sobre p_(cutoff+T).
      - Calcula AUC, decay absoluto (pp) y alerta de drift.

    La alerta de drift se emite si el AUC de la ola cae mas de
    drift_alert_threshold puntos porcentuales (absolutos) bajo el
    AUC de entrenamiento de esa misma ola (§5.4).

    Args:
        modelo: Estimador campeon ya entrenado (se clona, no se modifica).
        nombre_modelo: Nombre del modelo en el catalogo.
        input_dir: Directorio con las particiones CSV.
        config: Configuracion del sistema.

    Returns:
        Bloque 'backtesting' con waves, avg_auc_backtest, avg_decay_pct
        y drift_alert (True si alguna ola supera el umbral).
    """
    cutoff = config.get("backtest_train_cutoff", 6)
    drift_threshold = config.get("drift_alert_threshold", 5.0)
    sample_fraction = config.get("sample_fraction", 1.0)
    seed = config.get("random_seed", 42)

    particiones = _cargar_particiones(input_dir)
    nombres = list(particiones.keys())

    if len(nombres) <= cutoff:
        raise ValueError(
            f"Se necesitan mas de {cutoff} particiones para backtesting. "
            f"Solo hay {len(nombres)}."
        )

    ola_nombres = nombres[cutoff:]
    waves: List[Dict[str, Any]] = []
    alertas: List[str] = []

    for i, nombre_ola in enumerate(ola_nombres):
        # Expanding: entrena con p1..p_(cutoff+i), evalua p_(cutoff+i+1)
        nombres_train = nombres[: cutoff + i]
        df_train = pd.concat(
            [particiones[n] for n in nombres_train], ignore_index=True
        )
        df_ola = particiones[nombre_ola]

        X_train_bt, y_train_bt, X_ola, y_ola = _preprocesar_backtesting(
            df_train, df_ola, config, sample_fraction, seed
        )

        modelo_bt = _clonar_modelo(modelo)
        try:
            modelo_bt.fit(X_train_bt, y_train_bt)
        except Exception as e:
            print(f"  [Backtesting] {nombre_modelo} ola {nombre_ola} fallo: {e}. Se omite.")
            continue

        auc_train_ola = float(calcular_auc(modelo_bt, X_train_bt, y_train_bt))
        auc_ola = float(calcular_auc(modelo_bt, X_ola, y_ola))

        # decay_pct: relativo (§5.3) — para reportar en el JSON
        decay_pct = round((auc_train_ola - auc_ola) / auc_train_ola * 100, 4) if auc_train_ola else 0.0
        # decay_pp: absoluto en puntos porcentuales (§5.4) — para la alerta
        decay_pp = round((auc_train_ola - auc_ola) * 100, 4)
        n_obs = len(df_ola)
        alerta = decay_pp > drift_threshold

        etiqueta = nombre_ola.replace("_extrac.csv", "").replace(".csv", "")
        wave = {
            "partition": etiqueta,
            "auc_train_ola": round(auc_train_ola, 4),
            "auc": round(auc_ola, 4),
            "decay_pct": decay_pct,
            "n_obs": n_obs,
            "drift_alert": alerta,
        }
        waves.append(wave)

        estado = "⚠ ALERTA DRIFT" if alerta else "OK"
        print(
            f"  [{nombre_modelo}] {etiqueta}: "
            f"AUC_train={auc_train_ola:.4f} AUC={auc_ola:.4f} "
            f"decay={decay_pct:.2f}% ({decay_pp:.2f}pp) | {estado}"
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
) -> Dict[str, Any]:
    """Ejecuta el backtesting del campeon y guarda backtesting_results.json.

    Wrapper publico que llama a ejecutar_backtesting_modelo y persiste
    el resultado en el directorio de corrida (§8.4).

    Args:
        modelo: Estimador campeon ya entrenado.
        tipo_modelo: Clase del estimador (no se usa; se clona via clone()).
        input_dir: Directorio con las particiones CSV.
        directorio_corrida: Directorio de salida de la corrida actual.
        config: Configuracion del sistema.
        nombre_modelo: Nombre del modelo para los logs.

    Returns:
        Bloque 'backtesting' con waves, avg_auc_backtest y drift_alert.
    """
    print("\n" + "=" * 60)
    print("  BACKTESTING TEMPORAL (expanding walk-forward)")
    print("=" * 60)

    bloque = ejecutar_backtesting_modelo(modelo, nombre_modelo, input_dir, config)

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
