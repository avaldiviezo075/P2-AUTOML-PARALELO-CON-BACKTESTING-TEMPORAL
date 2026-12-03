"""Preprocesamiento de datos para el sistema AutoML - Venta Financiera.

Este modulo se encarga de cargar los datos (archivo unico o particiones),
excluir columnas no predictivas, imputar nulos, codificar variables
categoricas, normalizar las variables numericas y dividir en train/test.

Convenciones de limpieza (tomadas de la clase):
  - Variables numericas con nulos  -> se rellenan con 0 (ausencia = 0).
  - Variables categoricas con nulos -> se rellenan con "Otros".
  - Variables categoricas           -> LabelEncoder.
  - Variables numericas             -> StandardScaler (ajustado solo en train).
"""

from __future__ import annotations

import glob
import os
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


def _ruta_meses(input_dir: str, periodos: List[int] | None, drive_folder: str | None) -> List[str]:
    """Rutas de los pN_extrac.csv a leer.

    Con ``periodos`` se leen solo esos meses; si un archivo falta y hay
    ``drive_folder`` se descarga del Drive del curso (src/drive.py, logica del
    profesor). Sin ``periodos`` se leen todos los pN_extrac.csv del directorio.
    Nunca se leen los archivos _data_extra ni _targets_extra (estos ultimos
    traen informacion del futuro).
    """
    if periodos:
        from src.drive import asegurar_mes, ruta_mes
        cfg = {"input_dir": input_dir, "drive_folder": drive_folder}
        if drive_folder:
            return [asegurar_mes(cfg, p) for p in periodos]
        return [ruta_mes(cfg, p) for p in periodos]
    rutas = glob.glob(os.path.join(input_dir, "p*_extrac.csv"))
    return sorted(rutas, key=lambda r: int(os.path.basename(r).split("_")[0][1:]))


def cargar_dataset(
    input_path: str,
    sample_fraction: float,
    seed: int,
    columna_objetivo: str = "target",
    periodos: List[int] | None = None,
    drive_folder: str | None = None,
) -> pd.DataFrame:
    """Carga el dataset desde un archivo CSV o desde los meses pN_extrac.csv.

    Si ``input_path`` es un directorio se leen los meses indicados en
    ``periodos`` (Proyecto Final: p1..p5), uno por uno, y a cada mes se le
    aplica el muestreo estratificado antes de concatenar (asi la memoria no
    crece con el total de filas). Si es un archivo, se lee directamente.

    Args:
        input_path: Ruta al archivo CSV o al directorio de particiones.
        sample_fraction: Fraccion del dataset a conservar (0.0 a 1.0).
        seed: Semilla aleatoria para el muestreo estratificado.
        columna_objetivo: Nombre de la variable objetivo, usada para que el
            muestreo estratificado mantenga la proporcion de clases.
        periodos: Meses a leer (p. ej. [1, 2, 3, 4, 5]). None = todos.
        drive_folder: Carpeta de Drive del curso para descargar meses faltantes.

    Returns:
        DataFrame consolidado (y opcionalmente muestreado).
    """

    def _muestrear(df: pd.DataFrame) -> pd.DataFrame:
        if not 0.0 < sample_fraction < 1.0:
            return df
        estratificar_por = df[columna_objetivo] if columna_objetivo in df.columns else None
        muestra, _ = train_test_split(
            df, train_size=sample_fraction, stratify=estratificar_por, random_state=seed
        )
        return muestra

    if os.path.isdir(input_path):
        rutas = _ruta_meses(input_path, periodos, drive_folder)
        if not rutas:
            raise FileNotFoundError(f"No se encontraron archivos pN_extrac.csv en {input_path}.")
        faltantes = [r for r in rutas if not os.path.exists(r)]
        if faltantes:
            raise FileNotFoundError(f"Faltan meses: {faltantes}")
        print(f"[Preprocessing] Lectura de {len(rutas)} meses: "
              f"{[os.path.basename(r) for r in rutas]}")
        datos = pd.concat([_muestrear(pd.read_csv(r)) for r in rutas], ignore_index=True)
    elif os.path.isfile(input_path):
        print(f"[Preprocessing] Lectura del archivo: {input_path}")
        datos = _muestrear(pd.read_csv(input_path))
    else:
        raise FileNotFoundError(f"La ruta no existe: {input_path}")

    if 0.0 < sample_fraction < 1.0:
        print(f"[Preprocessing] Muestreo estratificado por mes: {sample_fraction:.0%} de los datos.")
    print(f"[Preprocessing] Registros consolidados: {len(datos)} filas x {datos.shape[1]} columnas.")
    return datos


def depurar_columnas(datos: pd.DataFrame, columnas_id: List[str]) -> pd.DataFrame:
    """Elimina columnas identificadoras o exogenas que no son features.

    Args:
        datos: DataFrame original.
        columnas_id: Lista de columnas a excluir.

    Returns:
        DataFrame sin las columnas indicadas.
    """
    presentes = [c for c in columnas_id if c in datos.columns]
    return datos.drop(columns=presentes, errors="ignore")


def imputar_nulos(datos: pd.DataFrame, categoricas: List[str]) -> pd.DataFrame:
    """Imputa valores nulos segun el tipo de cada columna.

    Numericas -> 0 (ausencia de valor), categoricas -> "Otros".

    Args:
        datos: DataFrame con posibles nulos.
        categoricas: Nombres de columnas categoricas.

    Returns:
        DataFrame sin nulos en las columnas tratadas.
    """
    datos = datos.copy()
    for columna in datos.columns:
        if columna in categoricas:
            datos[columna] = datos[columna].fillna("Otros").astype(str)
        else:
            datos[columna] = pd.to_numeric(datos[columna], errors="coerce").fillna(0)
    return datos


def codificar_categoricas(
    datos: pd.DataFrame, categoricas: List[str]
) -> Tuple[pd.DataFrame, Dict[str, LabelEncoder]]:
    """Aplica LabelEncoder a las columnas categoricas y guarda los encoders.

    Args:
        datos: DataFrame con columnas categoricas en texto.
        categoricas: Nombres de columnas a codificar.

    Returns:
        - DataFrame con las columnas codificadas numericamente.
        - Diccionario {columna: LabelEncoder} para reutilizacion en inferencia.
    """
    encoders: Dict[str, LabelEncoder] = {}
    for columna in categoricas:
        if columna not in datos.columns:
            continue
        codificador = LabelEncoder()
        datos[columna] = codificador.fit_transform(datos[columna].astype(str))
        encoders[columna] = codificador
    return datos, encoders


def dividir_datos(
    df: pd.DataFrame, columna_objetivo: str, test_size: float, seed: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Separa features y objetivo, y divide en train/test estratificado.

    Args:
        df: DataFrame limpio (includes la columna objetivo).
        columna_objetivo: Nombre de la variable a predecir.
        test_size: Proporcion para el conjunto de test.
        seed: Semilla aleatoria.

    Returns:
        - X_train, X_test, y_train, y_test (arrays numpy).
        - Lista con el nombre de las features.
    """
    y = df[columna_objetivo].astype(int).values
    X = df.drop(columns=[columna_objetivo])
    features = list(X.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    print(
        f"[Preprocessing] Split {1 - test_size:.0%}/{test_size:.0%}: "
        f"train={X_train.shape[0]} | test={X_test.shape[0]}"
    )
    return X_train, X_test, y_train, y_test, features


def normalizar_numericas(
    X_train: pd.DataFrame, X_test: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """Estandariza las features ajustando el scaler solo con train.

    Conserva los nombres de columnas (DataFrame) para evitar warnings de
    librerias como LightGBM al momento de predecir.

    Args:
        X_train: Matriz de entrenamiento.
        X_test: Matriz de test.

    Returns:
        - X_train escalado, X_test escalado y el scaler entrenado.
    """
    columnas = X_train.columns
    escalador = StandardScaler()
    X_train_esc = pd.DataFrame(escalador.fit_transform(X_train), columns=columnas, index=X_train.index)
    X_test_esc = pd.DataFrame(escalador.transform(X_test), columns=columnas, index=X_test.index)
    return X_train_esc, X_test_esc, escalador


def ejecutar_preprocesamiento(config: Dict[str, Any]) -> Dict[str, Any]:
    """Orquesta todas las etapas del preprocesamiento.

    Args:
        config: Diccionario de configuracion leido desde config.yaml.

    Returns:
        Diccionario con X_train, X_test, y_train, y_test, features y encoders.
    """
    print("=" * 60)
    print("  PREPROCESAMIENTO")
    print("=" * 60)

    columna_objetivo = config.get("columna_objetivo", "target")

    datos = cargar_dataset(
        config.get("input_dir"),
        config.get("sample_fraction", 1.0),
        config.get("random_seed", 42),
        columna_objetivo,
        periodos=config.get("periodos_entrenamiento"),
        drive_folder=config.get("drive_folder"),
    )
    datos = depurar_columnas(datos, config.get("columnas_id", []))
    categoricas = config.get("columnas_categoricas", [])
    datos = imputar_nulos(datos, categoricas)
    datos, encoders = codificar_categoricas(datos, categoricas)

    X_train, X_test, y_train, y_test, features = dividir_datos(
        datos, columna_objetivo, config.get("test_size", 0.30), config.get("random_seed", 42)
    )

    X_train, X_test, escalador = normalizar_numericas(X_train, X_test)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "features": features,
        "encoders": encoders,
        "escalador": escalador,
    }