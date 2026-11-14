"""Inferencia del campeon del parcial (Practica 3, Secciones 4 y 7.1).

Carga el campeon sin reentrenarlo, reconstruye el preprocesamiento del
entrenamiento reutilizando ``ejecutar_preprocesamiento`` (src/preprocessing.py)
y construye la referencia contra la que se monitorea cada mes.

El parcial no guardo el StandardScaler ni los LabelEncoder (solo viajaron por un
pickle temporal del DAG). Como ``ejecutar_preprocesamiento`` es determinista
(misma config, misma semilla), llamarlo de nuevo reproduce exactamente las
mismas transformaciones; la reconstruccion se valida comparando el AUC test del
campeon con el registrado en el parcial.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
import yaml
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.drift import (  # noqa: E402
    asignar_deciles,
    asignar_grupos_referencia,
    calcular_cortes,
    clasificar_semaforo,
    distribucion_categorica,
    distribucion_por_cortes,
    kl,
    kl_categorica,
    matriz_transicion,
    nivel_por_proporcion,
    peor_nivel,
    porcentaje_nulos,
    proporciones_enteros,
    psi,
    psi_categorica,
)
from src.evaluation import calcular_auc, obtener_puntajes  # noqa: E402
from src.preprocessing import cargar_dataset, ejecutar_preprocesamiento  # noqa: E402


# =============================================================================
# Configuracion y rutas
# =============================================================================

def cargar_config(ruta: str | None = None) -> Dict[str, Any]:
    """Lee config.yaml y convierte las rutas relativas en absolutas.

    Args:
        ruta: Ruta del config.yaml; por defecto ``config/config.yaml`` del proyecto.

    Returns:
        Diccionario de configuracion con ``input_dir`` y ``output_dir`` absolutos
        (igual que el DAG del parcial) y las rutas del bloque ``inference``
        resueltas contra la raiz del proyecto.
    """
    ruta = ruta or os.path.join(PROJECT_ROOT, "config", "config.yaml")
    with open(ruta, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["input_dir"] = os.path.join(PROJECT_ROOT, cfg.get("input_dir", "data/input"))
    cfg["output_dir"] = os.path.join(PROJECT_ROOT, cfg.get("output_dir", "data/output"))
    inf = cfg.setdefault("inference", {})
    for clave in ("ruta_modelo_respaldo", "ruta_metadata_campeon", "output_dir", "referencia_dir"):
        if inf.get(clave) and not os.path.isabs(inf[clave]):
            inf[clave] = os.path.join(PROJECT_ROOT, inf[clave])
    return cfg


def _hash_archivo(ruta: str) -> str:
    """MD5 de un archivo (reutiliza ``_hash_datos`` del parcial, que acepta un archivo)."""
    from src.registry import _hash_datos
    return _hash_datos(ruta)


# =============================================================================
# Campeon
# =============================================================================

def _cargar_desde_registry(nombre: str, stage: str) -> Dict[str, Any] | None:
    """Intenta cargar el campeon desde el Model Registry de MLflow.

    Args:
        nombre: Nombre del modelo registrado.
        stage: Stage de la version a cargar (el parcial promueve a Production).

    Returns:
        Diccionario con modelo, version y run_id, o None si el Registry no
        esta disponible o no contiene el modelo.
    """
    try:
        import mlflow
        from mlflow.tracking import MlflowClient
    except ImportError:
        return None
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "5")
    try:
        client = MlflowClient()
        versiones = client.get_latest_versions(nombre, stages=[stage])
        if not versiones:
            return None
        mv = versiones[0]
        ruta = mlflow.artifacts.download_artifacts(
            run_id=mv.run_id, artifact_path=f"modelos/{nombre}_model.pkl"
        )
        return {"modelo": joblib.load(ruta), "version": str(mv.version), "run_id": mv.run_id,
                "origen": "registry", "ruta": ruta}
    except Exception as e:  # Registry caido o sin el modelo: se usa el artefacto
        print(f"[Inferencia] Registry no disponible ({type(e).__name__}); se usa el artefacto del parcial.")
        return None


def cargar_campeon(config: Dict[str, Any]) -> Dict[str, Any]:
    """Carga el campeon del parcial sin reentrenarlo.

    Primero intenta el Model Registry (stage del parcial). Si no esta disponible,
    usa el mismo artefacto .pkl del parcial (la Seccion 2 lo admite).

    Args:
        config: Configuracion (bloque ``inference``).

    Returns:
        Diccionario con ``modelo``, ``nombre``, ``version``, ``origen``,
        ``ruta`` y ``hash_modelo``.
    """
    inf = config["inference"]
    nombre = inf["nombre_campeon"]
    cargado = _cargar_desde_registry(nombre, inf.get("modelo_stage", "Production"))
    if cargado is None:
        ruta = inf["ruta_modelo_respaldo"]
        if not os.path.exists(ruta):
            raise FileNotFoundError(f"No se encontro el artefacto del campeon: {ruta}")
        cargado = {"modelo": joblib.load(ruta), "run_id": None, "origen": "artefacto", "ruta": ruta}
    hash_modelo = _hash_archivo(cargado["ruta"])
    # La identidad del modelo es el hash de su artefacto: asi la misma corrida de
    # inferencia se reconoce igual se cargue el campeon del Registry o del .pkl.
    # La version del Registry (si hay) se conserva aparte, solo como informacion.
    cargado["version_registry"] = cargado.get("version")
    cargado["version"] = f"artefacto:{hash_modelo[:12]}"
    cargado["nombre"] = nombre
    cargado["hash_modelo"] = hash_modelo
    print(f"[Inferencia] Campeon '{nombre}' cargado desde {cargado['origen']} (version {cargado['version']}, "
          f"registry v{cargado['version_registry']})." if cargado["version_registry"] else
          f"[Inferencia] Campeon '{nombre}' cargado desde {cargado['origen']} (version {cargado['version']}).")
    return cargado


# =============================================================================
# Score y calibracion
# =============================================================================

def obtener_log_odds(modelo: Any, X: Any) -> np.ndarray:
    """Devuelve el log-odds continuo de la clase positiva.

    Para Naive Bayes usa la diferencia de log-verosimilitudes conjuntas, que no
    se satura como ``predict_proba``. Si el modelo no la ofrece, usa el logit de
    la probabilidad (acotada) o la funcion de decision.

    Args:
        modelo: Modelo ya entrenado.
        X: Matriz de features preprocesada.

    Returns:
        Arreglo 1-D de log-odds.
    """
    if hasattr(modelo, "predict_joint_log_proba"):
        jll = np.asarray(modelo.predict_joint_log_proba(X))
        clases = list(getattr(modelo, "classes_", [0, 1]))
        return jll[:, clases.index(1)] - jll[:, clases.index(0)]
    puntajes, tipo = obtener_puntajes(modelo, X)
    if tipo == "probabilidad":
        p = np.clip(puntajes, 1e-12, 1 - 1e-12)
        return np.log(p / (1 - p))
    return np.asarray(puntajes, dtype=float)


def ajustar_calibrador(log_odds: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    """Ajusta una calibracion sigmoide (Platt) sobre el log-odds del modelo.

    Los pesos del modelo no cambian. El log-odds del Naive Bayes tiene colas
    extremas (hasta millones en valor absoluto) que dominarian la desviacion
    estandar y dejarian casi todos los scores iguales; por eso primero se aplica
    ``arcsinh`` (monotona, conserva el orden y no genera empates) y luego se
    aprende ``p = sigmoide(a * z + b)`` con ``z = (arcsinh(log_odds) - mu) / sd``.

    Args:
        log_odds: Log-odds del modelo en un conjunto con target conocido.
        y: Target binario correspondiente.

    Returns:
        Diccionario con mu, sd, a y b (sobre ``arcsinh(log_odds)``).
    """
    t = np.arcsinh(np.asarray(log_odds, dtype=float))
    mu = float(np.mean(t))
    sd = float(np.std(t)) or 1.0
    z = ((t - mu) / sd).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, max_iter=1000)
    lr.fit(z, y)
    return {"mu": mu, "sd": sd, "a": float(lr.coef_[0][0]), "b": float(lr.intercept_[0])}


def aplicar_calibrador(log_odds: np.ndarray, calibrador: Dict[str, float]) -> np.ndarray:
    """Convierte log-odds en probabilidad de compra con el calibrador de Platt.

    Args:
        log_odds: Log-odds del modelo.
        calibrador: Salida de ``ajustar_calibrador``.

    Returns:
        Probabilidades en [0, 1].
    """
    t = np.arcsinh(np.asarray(log_odds, dtype=float))
    z = (t - calibrador["mu"]) / calibrador["sd"]
    return expit(calibrador["a"] * z + calibrador["b"])


# =============================================================================
# Referencia del monitoreo (D10, D13)
# =============================================================================

def _perfil_variable(serie: pd.Series, categorica: bool, n_cortes: int, otros: str) -> Dict[str, Any]:
    """Construye el perfil de referencia de una variable (cortes o categorias)."""
    perfil: Dict[str, Any] = {"pct_nulos": porcentaje_nulos(serie)}
    if categorica:
        frec = distribucion_categorica(serie, sorted(serie.dropna().astype(str).unique()), otros)
        perfil.update({"tipo": "categorica", "categorias": list(frec.keys()), "dist": frec})
    else:
        cortes = calcular_cortes(serie, n_cortes)
        perfil.update({
            "tipo": "numerica",
            "cortes": cortes,
            "dist": [float(x) for x in distribucion_por_cortes(serie, cortes)],
        })
    return perfil


def construir_referencia(config: Dict[str, Any], forzar: bool = False) -> Dict[str, Any]:
    """Reconstruye el preprocesamiento del campeon y guarda la referencia del monitoreo.

    Pasos:
      1. Llama a ``ejecutar_preprocesamiento`` (misma funcion y config del parcial).
      2. Verifica que el AUC test del campeon sea el del parcial (si no, aborta).
      3. Toma de la muestra train/test las filas de los meses de referencia (D10).
      4. Ajusta la calibracion Platt con el test de esos meses.
      5. Calcula y guarda los cortes y distribuciones de referencia (crudo,
         preprocesado y score).

    Es idempotente: si la referencia ya existe y ``forzar`` es False, solo la lee.

    Args:
        config: Configuracion completa (salida de ``cargar_config``).
        forzar: Si es True, reconstruye aunque ya exista.

    Returns:
        Resumen de la referencia (el mismo que se guarda en referencia_resumen.json).
    """
    inf = config["inference"]
    mon = config["monitoreo_drift"]
    ref_dir = inf["referencia_dir"]
    ruta_json = os.path.join(ref_dir, "referencia_resumen.json")
    ruta_pkl = os.path.join(ref_dir, "referencia.pkl")
    if os.path.exists(ruta_json) and os.path.exists(ruta_pkl) and not forzar:
        with open(ruta_json, "r", encoding="utf-8") as f:
            return json.load(f)

    os.makedirs(ref_dir, exist_ok=True)
    objetivo = config.get("columna_objetivo", "target")
    categoricas: List[str] = config.get("columnas_categoricas", [])
    meses_ref: List[str] = mon["meses_referencia"]
    n_cortes = int(mon.get("n_cortes", 10))
    otros = mon.get("categoria_otros", "Otros")

    # 1. Mismo preprocesamiento del parcial
    datos = ejecutar_preprocesamiento(config)
    X_train, X_test = datos["X_train"], datos["X_test"]
    y_train, y_test = datos["y_train"], datos["y_test"]
    features: List[str] = datos["features"]

    # 2. Verificacion del AUC contra el parcial
    campeon = cargar_campeon(config)
    modelo = campeon["modelo"]
    with open(inf["ruta_metadata_campeon"], "r", encoding="utf-8") as f:
        perf = json.load(f)["performance"]
    auc_test = calcular_auc(modelo, X_test, y_test)
    auc_train = calcular_auc(modelo, X_train, y_train)
    verificacion = {
        "auc_test_reconstruido": round(auc_test, 6),
        "auc_test_parcial": perf["auc_test"],
        "auc_train_reconstruido": round(auc_train, 6),
        "auc_train_parcial": perf["auc_train"],
        "tolerancia": inf["tolerancia_auc"],
    }
    verificacion["coincide"] = bool(
        abs(auc_test - perf["auc_test"]) <= inf["tolerancia_auc"]
        and abs(auc_train - perf["auc_train"]) <= inf["tolerancia_auc"]
    )
    print(f"[Referencia] Verificacion AUC: {verificacion}")
    if not verificacion["coincide"]:
        raise RuntimeError(
            "El preprocesamiento reconstruido no reproduce el AUC del parcial: "
            f"{verificacion}. Se detiene la construccion de la referencia."
        )

    # 3. Filas de los meses de referencia (el mes se recupera por el indice del muestreo)
    raw = cargar_dataset(config["input_dir"], config.get("sample_fraction", 1.0),
                         config.get("random_seed", 42), objetivo)
    col_mes = inf["columna_mes"]
    X_all = pd.concat([X_train, X_test])
    if not X_all.index.sort_values().equals(raw.index.sort_values()):
        raise RuntimeError("La muestra cruda no coincide con la del preprocesamiento (indices distintos).")
    mes_all = raw.loc[X_all.index, col_mes]
    X_ref = X_all[mes_all.isin(meses_ref)]
    raw_ref = raw.loc[X_ref.index, features]
    mes_test = raw.loc[X_test.index, col_mes]
    mask_test = mes_test.isin(meses_ref).to_numpy()

    # 4. Calibracion Platt con el test de los meses de referencia
    lo_test = obtener_log_odds(modelo, X_test[mask_test])
    calibrador = ajustar_calibrador(lo_test, np.asarray(y_test)[mask_test])
    prob_ref = aplicar_calibrador(obtener_log_odds(modelo, X_ref), calibrador)
    prob_modelo_ref = obtener_puntajes(modelo, X_ref)[0]

    # 5. Perfiles de referencia
    perfil_crudo = {c: _perfil_variable(raw_ref[c], c in categoricas, n_cortes, otros) for c in features}
    perfil_prep = {c: _perfil_variable(X_ref[c], c in categoricas, n_cortes, otros) for c in features}
    cortes_score = calcular_cortes(prob_ref, n_cortes)
    perfil_score = {
        "cortes": cortes_score,
        "dist": [float(x) for x in distribucion_por_cortes(prob_ref, cortes_score)],
    }

    diagnostico_score = {
        "n_filas_referencia": int(len(X_ref)),
        "filas_por_mes": {m: int(n) for m, n in mes_all[mes_all.isin(meses_ref)].value_counts().sort_index().items()},
        "prob_modelo_pct_extremos": round(float(np.mean((prob_modelo_ref < 1e-3) | (prob_modelo_ref > 1 - 1e-3)) * 100), 2),
        "prob_modelo_valores_unicos": int(pd.Series(prob_modelo_ref).nunique()),
        "score_calibrado_valores_unicos": int(pd.Series(prob_ref).nunique()),
        "score_calibrado_cortes_unicos": len(cortes_score),
        "score_calibrado_min": float(prob_ref.min()),
        "score_calibrado_max": float(prob_ref.max()),
    }

    # Grupos de ejecucion de la referencia (cortes de puntuacion fijos, para ver desplazamientos)
    from src.monitoring import contar_filas_csv
    from src.posprocessing import calcular_puntuacion
    dist_ge = config["posprocesamiento"]["dist_ge"]
    n_grupos = len(dist_ge) - 1
    punt_ref = calcular_puntuacion(raw.loc[X_ref.index], prob_ref, config)["puntuacion_tlv"].to_numpy()
    cortes_punt = [float(c) for c in np.quantile(punt_ref, dist_ge[1:-1])]
    grupos_ref = asignar_grupos_referencia(punt_ref, cortes_punt, n_grupos)
    perfil_grupos = {
        "cortes_puntuacion": cortes_punt,
        "dist": proporciones_enteros(grupos_ref, list(range(1, n_grupos + 1))),
    }

    # Volumen y fecha de cada mes de referencia (insumo de la llegada de datos)
    volumen, fechas = {}, {}
    for m in meses_ref:
        ruta_m = os.path.join(config["input_dir"], inf["patron_archivo_mes"].format(mes=m))
        volumen[m] = contar_filas_csv(ruta_m)
        fechas[m] = int(pd.read_csv(ruta_m, usecols=[inf["columna_fecha"]], nrows=1).iloc[0, 0])

    # Scores del ultimo mes de referencia completo (para la matriz de transicion de p7)
    mes_ant = mon["mes_anterior_referencia"]
    d_ant = cargar_mes(config, mes_ant)
    X_ant = preprocesar_mes(config, d_ant["df"], {"features": features, "encoders": datos["encoders"],
                                                   "escalador": datos["escalador"]})
    prob_ant = generar_scores(modelo, X_ant, calibrador)
    pd.DataFrame({inf["columna_id"]: d_ant["df"][inf["columna_id"]].to_numpy(), "prob": prob_ant}).to_csv(
        os.path.join(ref_dir, f"scores_{mes_ant}.csv"), index=False)

    resumen = {
        "meses_referencia": meses_ref,
        "grupos": perfil_grupos,
        "volumen_filas": volumen,
        "fechas_referencia": fechas,
        "n_cortes": n_cortes,
        "modelo": {k: campeon[k] for k in ("nombre", "version", "origen", "hash_modelo")},
        "verificacion_auc": verificacion,
        "calibrador": calibrador,
        "features": features,
        "categoricas": [c for c in categoricas if c in features],
        "score": perfil_score,
        "diagnostico_score": diagnostico_score,
        "crudo": perfil_crudo,
        "preprocesado": perfil_prep,
    }
    with open(ruta_json, "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2)
    joblib.dump({
        "features": features,
        "encoders": datos["encoders"],
        "escalador": datos["escalador"],
        "calibrador": calibrador,
        "meses_referencia": meses_ref,
    }, ruta_pkl)
    print(f"[Referencia] Guardada en {ref_dir}")
    return resumen


# =============================================================================
# Inferencia de un mes (Seccion 4)
# =============================================================================

def config_hash_archivo(ruta: str | None = None) -> str:
    """MD5 del contenido de config.yaml (independiente de las rutas de cada maquina).

    Args:
        ruta: Ruta del config.yaml; por defecto el del proyecto.

    Returns:
        Hash MD5 hexadecimal.
    """
    from src.registry import _config_hash
    ruta = ruta or os.path.join(PROJECT_ROOT, "config", "config.yaml")
    with open(ruta, "r", encoding="utf-8") as f:
        return _config_hash(yaml.safe_load(f))


def cargar_mes(config: Dict[str, Any], mes: str) -> Dict[str, Any]:
    """Lee el mes a puntuar, valida su fecha y descarta el target.

    Verifica que ``p_fecinformacion`` tenga un unico valor y que, tras descartar
    el target, la columna ya no exista (el pipeline no puede puntuar con el target).

    Args:
        config: Configuracion completa.
        mes: Identificador del mes (por ejemplo ``"p7"``).

    Returns:
        Diccionario con ``df`` (sin target), ``ruta``, ``data_hash``,
        ``n_filas`` y ``fecha`` (valor de p_fecinformacion).
    """
    inf = config["inference"]
    ruta = os.path.join(config["input_dir"], inf["patron_archivo_mes"].format(mes=mes))
    if not os.path.exists(ruta):
        raise FileNotFoundError(f"No existe el archivo del mes {mes}: {ruta}")
    df = pd.read_csv(ruta)
    col_fecha = inf["columna_fecha"]
    fechas = df[col_fecha].dropna().unique()
    if len(fechas) != 1:
        raise ValueError(f"{mes}: se esperaba una unica {col_fecha}, hay {len(fechas)}: {fechas[:5]}")
    objetivo = config.get("columna_objetivo", "target")
    df = df.drop(columns=[objetivo], errors="ignore")
    if objetivo in df.columns:
        raise RuntimeError(f"El target '{objetivo}' sigue presente tras descartarlo.")
    return {"df": df, "ruta": ruta, "data_hash": _hash_archivo(ruta),
            "n_filas": int(len(df)), "fecha": int(fechas[0])}


def preprocesar_mes(config: Dict[str, Any], df: pd.DataFrame, referencia: Dict[str, Any]) -> pd.DataFrame:
    """Aplica al mes el mismo preprocesamiento del entrenamiento (solo transform).

    Reutiliza ``depurar_columnas`` e ``imputar_nulos`` de preprocessing.py y aplica
    los encoders y el scaler reconstruidos (categoria desconocida -> -1, columnas
    alineadas con las features del entrenamiento), como ``_preprocesar_ola`` del
    backtesting.

    Args:
        config: Configuracion completa.
        df: Mes sin target.
        referencia: Contenido de referencia.pkl (features, encoders, escalador).

    Returns:
        DataFrame preprocesado con las columnas de ``referencia['features']``.
    """
    from src.preprocessing import depurar_columnas, imputar_nulos
    features = referencia["features"]
    x = depurar_columnas(df, config.get("columnas_id", []))
    x = imputar_nulos(x, config.get("columnas_categoricas", []))
    for col, enc in referencia["encoders"].items():
        if col in x.columns:
            codigos = {c: i for i, c in enumerate(enc.classes_)}
            x[col] = x[col].astype(str).map(codigos).fillna(-1).astype(int)
    x = x.reindex(columns=features, fill_value=0)
    return pd.DataFrame(referencia["escalador"].transform(x), columns=features, index=x.index)


def generar_scores(modelo: Any, X: pd.DataFrame, calibrador: Dict[str, float]) -> np.ndarray:
    """Calcula la probabilidad de compra calibrada de cada cliente.

    Args:
        modelo: Campeon del parcial.
        X: Mes preprocesado.
        calibrador: Calibrador de Platt de la referencia.

    Returns:
        Probabilidades en [0, 1], una por fila.
    """
    return aplicar_calibrador(obtener_log_odds(modelo, X), calibrador)


def calcular_corrida_inf(mes: str, version: str, data_hash: str, git_commit: str, config_hash: str) -> str:
    """Identificador determinista de una corrida de inferencia.

    La misma combinacion mes + modelo + datos + codigo + config da siempre el
    mismo identificador, por lo que re-ejecutar un mes reutiliza la misma carpeta.

    Args:
        mes: Mes procesado.
        version: Version del modelo campeon.
        data_hash: Hash del archivo del mes.
        git_commit: Commit del codigo.
        config_hash: Hash del config.yaml.

    Returns:
        Primeros 16 caracteres del MD5 de la combinacion.
    """
    import hashlib
    clave = "|".join([mes, version, data_hash, git_commit, config_hash])
    return hashlib.md5(clave.encode()).hexdigest()[:16]


# =============================================================================
# Monitoreo del mes (Seccion 7)
# =============================================================================

def _numero_mes(mes: str) -> int:
    """Numero de un identificador de mes (``"p7"`` -> 7)."""
    return int(mes.lstrip("p"))


def _fecha_esperada(resumen_ref: Dict[str, Any], mes: str, mes_base: str) -> int:
    """Fecha ``p_fecinformacion`` que correspondia al mes (mensual desde el mes base)."""
    base = int(resumen_ref["fechas_referencia"][mes_base])
    anio, m = base // 10000, (base // 100) % 100
    total = anio * 12 + (m - 1) + (_numero_mes(mes) - _numero_mes(mes_base))
    return (total // 12) * 10000 + (total % 12 + 1) * 100 + base % 100


def _scores_mes_anterior(config: Dict[str, Any], mes: str, resumen_ref: Dict[str, Any]):
    """Busca los scores por cliente del mes anterior.

    Para el primer mes posterior a la referencia usa los scores guardados en la
    referencia; para los siguientes usa la corrida mas reciente del mes anterior.

    Returns:
        (DataFrame con id y prob, nombre del mes anterior) o (None, nombre).
    """
    inf = config["inference"]
    anterior = f"p{_numero_mes(mes) - 1}"
    if anterior == config["monitoreo_drift"]["mes_anterior_referencia"]:
        ruta = os.path.join(inf["referencia_dir"], f"scores_{anterior}.csv")
    else:
        base = Path(inf["output_dir"], anterior)
        candidatas = sorted(base.glob("*/scores_clientes.csv"), key=lambda r: r.stat().st_mtime,
                            reverse=True) if base.exists() else []
        ruta = str(candidatas[0]) if candidatas else None
    if ruta and os.path.exists(ruta):
        return pd.read_csv(ruta, usecols=[inf["columna_id"], "prob"]), anterior
    return None, anterior


def monitorear_mes(
    config: Dict[str, Any],
    mes: str,
    meta: Dict[str, Any],
    df_crudo: pd.DataFrame,
    X: pd.DataFrame,
    df_post: pd.DataFrame,
    resumen_ref: Dict[str, Any],
    tareas: Dict[str, Any],
) -> Dict[str, Any]:
    """Calcula las tres dimensiones del monitoreo y el estado general del mes.

    Secuencia: referencia -> estado actual -> metrica -> alerta -> plan de accion.
      * Datos: PSI y KL por variable de entrada del modelo (preprocesadas, tal
        como entran al modelo) y porcentaje de nulos del dato crudo.
      * Calidad predictiva sin target: PSI y KL del score, deciles, grupos de
        ejecucion frente a la referencia y matriz de transicion de deciles.
      * Tecnologica: llegada de datos, tiempos por tarea, CPU y RAM.

    Args:
        config: Configuracion completa.
        mes: Mes monitoreado.
        meta: Metadatos de la corrida (n_filas, fecha, corrida_inf, ...).
        df_crudo: Mes crudo sin target.
        X: Mes preprocesado.
        df_post: Salida del posprocesamiento (id, prob, puntuacion, grupo).
        resumen_ref: Referencia (referencia_resumen.json).
        tareas: Tiempos y uso de CPU/RAM por tarea del DAG.

    Returns:
        Reporte del mes (se guarda como monitoring_report.json).
    """
    from src.monitoring import capturar_cpu_ram, contar_filas_csv, llegada_datos
    from src.posprocessing import calcular_puntuacion

    inf, mon = config["inference"], config["monitoreo_drift"]
    eps = float(mon["epsilon"])
    umb_psi, umb_kl = mon["umbrales_psi"], mon["umbrales_kl"]
    otros = mon.get("categoria_otros", "Otros")
    features = resumen_ref["features"]
    categoricas = set(resumen_ref["categoricas"])

    # ---- Datos -------------------------------------------------------------
    variables: Dict[str, Dict[str, Any]] = {}
    for col in features:
        ref = resumen_ref["preprocesado"][col]
        if col in categoricas:
            cats = [c for c in ref["categorias"] if c != otros]
            act = distribucion_categorica(X[col], cats, otros)
            v_psi, v_kl = psi_categorica(ref["dist"], act, eps), kl_categorica(ref["dist"], act, eps)
        else:
            act = distribucion_por_cortes(X[col], ref["cortes"])
            v_psi, v_kl = psi(ref["dist"], act, eps), kl(ref["dist"], act, eps)
        crudo = df_crudo[col] if col in categoricas else pd.to_numeric(df_crudo[col], errors="coerce")
        variables[col] = {
            "psi": round(v_psi, 6), "kl": round(v_kl, 6),
            "nivel_psi": clasificar_semaforo(v_psi, *umb_psi),
            "nivel_kl": clasificar_semaforo(v_kl, *umb_kl),
            "pct_nulos": round(porcentaje_nulos(crudo), 3),
            "pct_nulos_referencia": round(resumen_ref["crudo"][col]["pct_nulos"], 3),
            "n_bins": len(ref["dist"]),
        }
        variables[col]["nivel"] = peor_nivel([variables[col]["nivel_psi"], variables[col]["nivel_kl"]])
    dim_datos = nivel_por_proporcion([v["nivel"] for v in variables.values()],
                                     mon["pct_variables_moderado"], mon["pct_variables_alto"])
    dim_datos["variables"] = variables
    dim_datos["mas_inestables"] = [
        {"variable": c, "psi": v["psi"], "kl": v["kl"], "nivel": v["nivel"]}
        for c, v in sorted(variables.items(), key=lambda kv: kv[1]["psi"], reverse=True)[:10]
    ]

    # ---- Calidad predictiva sin target ---------------------------------------
    sc = resumen_ref["score"]
    prob = df_post["prob"].to_numpy()
    dist_score = distribucion_por_cortes(prob, sc["cortes"])
    s_psi, s_kl = psi(sc["dist"], dist_score, eps), kl(sc["dist"], dist_score, eps)
    n_dec = len(sc["cortes"]) + 1
    dec_act = asignar_deciles(prob, sc["cortes"])

    n_grupos = len(config["posprocesamiento"]["dist_ge"]) - 1
    punt = calcular_puntuacion(df_crudo, prob, config)["puntuacion_tlv"].to_numpy()
    g_ref = resumen_ref["grupos"]
    etiquetas = list(range(1, n_grupos + 1))
    g_act = proporciones_enteros(asignar_grupos_referencia(punt, g_ref["cortes_puntuacion"], n_grupos), etiquetas)
    g_psi, g_kl = psi(g_ref["dist"], g_act, eps), kl(g_ref["dist"], g_act, eps)
    oficial = proporciones_enteros(df_post["grupo_ejec_tlv"].astype(int).to_numpy(), etiquetas)

    prev, mes_prev = _scores_mes_anterior(config, mes, resumen_ref)
    if prev is not None:
        col_id = inf["columna_id"]
        transicion = matriz_transicion(prev[col_id], asignar_deciles(prev["prob"], sc["cortes"]),
                                       df_post[col_id], dec_act, n_dec)
        transicion["mes_anterior"] = mes_prev
    else:
        transicion = {"mes_anterior": mes_prev, "nota": "sin scores del mes anterior"}

    niveles_calidad = [clasificar_semaforo(s_psi, *umb_psi), clasificar_semaforo(s_kl, *umb_kl),
                       clasificar_semaforo(g_psi, *umb_psi)]
    dim_calidad = {
        "nivel": peor_nivel(niveles_calidad),
        "score": {"psi": round(s_psi, 6), "kl": round(s_kl, 6),
                  "nivel_psi": niveles_calidad[0], "nivel_kl": niveles_calidad[1],
                  "media": round(float(prob.mean()), 6)},
        "deciles": {"referencia": sc["dist"], "actual": [float(x) for x in dist_score]},
        "grupos_vs_referencia": {"psi": round(g_psi, 6), "kl": round(g_kl, 6), "nivel_psi": niveles_calidad[2],
                                 "referencia": g_ref["dist"], "actual": g_act},
        "grupos_campana_qcut": oficial,
        "transicion_deciles": transicion,
    }

    # ---- Tecnologica -------------------------------------------------------------
    ut = mon["umbrales_tecnologicos"]
    mes_base = mon["mes_anterior_referencia"]
    ruta_prev = os.path.join(config["input_dir"], inf["patron_archivo_mes"].format(mes=f"p{_numero_mes(mes) - 1}"))
    filas_prev = contar_filas_csv(ruta_prev) if os.path.exists(ruta_prev) else None
    llegada = llegada_datos(meta["n_filas"], meta["fecha"], _fecha_esperada(resumen_ref, mes, mes_base), filas_prev)
    t_total = round(sum(t.get("tiempo_s", 0) for t in tareas.values()), 2)
    cpu_ram = capturar_cpu_ram()
    cpu_max = max([cpu_ram["cpu_percent"]] + [t.get("cpu_percent", 0) for t in tareas.values()])
    ram_max = max([cpu_ram["ram_percent"]] + [t.get("ram_percent", 0) for t in tareas.values()])
    niveles_tec = {
        "fecha": "estable" if llegada["fecha_coincide"] else "alto",
        "volumen": clasificar_semaforo(abs(llegada["variacion_filas_pct"] or 0.0), *ut["variacion_filas_pct"]),
        "tiempo": clasificar_semaforo(t_total, *ut["tiempo_total_s"]),
        "cpu": clasificar_semaforo(cpu_max, *ut["cpu_pct"]),
        "ram": clasificar_semaforo(ram_max, *ut["ram_pct"]),
    }
    dim_tec = {
        "nivel": peor_nivel(niveles_tec.values()),
        "niveles": niveles_tec,
        "llegada_datos": llegada,
        "tiempo_total_tareas_s": t_total,
        "cpu_pct_max": cpu_max,
        "ram_pct_max": ram_max,
        "tareas": tareas,
    }

    # ---- Estado general y plan de accion -------------------------------------------
    estado = peor_nivel([dim_datos["nivel"], dim_calidad["nivel"], dim_tec["nivel"]])
    return {
        "mes": mes,
        "corrida_inf": meta["corrida_inf"],
        "referencia": {"meses": resumen_ref["meses_referencia"], "n_cortes": resumen_ref["n_cortes"]},
        "estado_general": estado,
        "semaforo": {"datos": dim_datos["nivel"], "calidad_predictiva": dim_calidad["nivel"],
                     "tecnologica": dim_tec["nivel"]},
        "plan_accion": {"nivel": estado, "accion": mon["plan_accion"][estado]},
        "umbrales": {"psi": umb_psi, "kl": umb_kl, "tecnologicos": ut,
                     "pct_variables": [mon["pct_variables_moderado"], mon["pct_variables_alto"]]},
        "datos": dim_datos,
        "calidad_predictiva": dim_calidad,
        "tecnologica": dim_tec,
    }


# =============================================================================
# Trazabilidad en el gestor de experimentos (Seccion 8)
# =============================================================================

def _iniciar_mlflow(config: Dict[str, Any]):
    """Configura MLflow para la inferencia y devuelve el modulo.

    La URI sale de ``MLFLOW_TRACKING_URI`` (la define docker-compose) o, en su
    defecto, de ``mlflow.tracking_uri`` de config.yaml. Usa el experimento propio
    de la inferencia (``inference.experiment_name``); el del parcial no se toca.
    """
    import mlflow
    uri = os.environ.get("MLFLOW_TRACKING_URI") or config.get("mlflow", {}).get("tracking_uri")
    if uri:
        mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(config["inference"]["experiment_name"])
    return mlflow


def _buscar_run_por_tag(mlflow: Any, config: Dict[str, Any], etapa: str, corrida_inf: str) -> str | None:
    """Busca el run de una etapa (inferencia o monitoreo) de una corrida de inferencia.

    Permite que re-ejecutar un mes reutilice sus runs en lugar de crear otros.

    Returns:
        run_id del run existente o None.
    """
    exp = mlflow.get_experiment_by_name(config["inference"]["experiment_name"])
    if exp is None:
        return None
    runs = mlflow.search_runs(
        experiment_ids=[exp.experiment_id],
        filter_string=f"tags.corrida_inf = '{corrida_inf}' and tags.etapa = '{etapa}'",
        max_results=1, output_format="list",
    )
    return runs[0].info.run_id if runs else None


def _tags_trazabilidad(meta: Dict[str, Any], airflow_run_id: str) -> Dict[str, str]:
    """Tags comunes de trazabilidad de una corrida de inferencia."""
    from src.registry import _git_branch, _git_commit, _imagen_docker
    return {
        "mes": meta["mes"],
        "corrida_inf": meta["corrida_inf"],
        "model_version": str(meta["model_version"]),
        "registry_version": str(meta.get("model_registry_version") or "no-aplica"),
        "data_hash": meta["data_hash"],
        "git_commit": _git_commit(),
        "git_branch": _git_branch(),
        "docker_image": _imagen_docker(),
        "airflow_dag_run_id": airflow_run_id,
        "config_hash": config_hash_archivo(),
    }


def registrar_inferencia(
    config: Dict[str, Any], meta: Dict[str, Any], resumen_grupos_csv: str, airflow_run_id: str
) -> str:
    """Registra (o actualiza) el run de inferencia del mes.

    Tags: mes, model_version, data_hash, git_commit, docker_image,
    airflow_dag_run_id y n_clientes (Seccion 8). Los scores por cliente no se suben;
    solo el resumen por grupo.

    Args:
        config: Configuracion completa.
        meta: Metadatos de la corrida (mes, corrida_inf, model_version, data_hash, n_filas).
        resumen_grupos_csv: Ruta de resumen_grupos.csv.
        airflow_run_id: Identificador del DAG run.

    Returns:
        run_id del run de inferencia.
    """
    mlflow = _iniciar_mlflow(config)
    run_id = _buscar_run_por_tag(mlflow, config, "inferencia", meta["corrida_inf"])
    nombre = f"inferencia_{meta['mes']}_{meta['corrida_inf']}"
    with mlflow.start_run(run_id=run_id) if run_id else mlflow.start_run(run_name=nombre) as run:
        mlflow.set_tags({**_tags_trazabilidad(meta, airflow_run_id), "etapa": "inferencia",
                         "model_name": config["inference"]["nombre_campeon"],
                         "n_clientes": str(meta["n_filas"])})
        mlflow.log_metric("n_clientes", meta["n_filas"])
        resumen = pd.read_csv(resumen_grupos_csv)
        for _, fila in resumen.iterrows():
            mlflow.log_metric(f"pct_grupo_{int(fila['grupo_ejec_tlv'])}", float(fila["pct_clientes"]))
        mlflow.log_artifact(resumen_grupos_csv, artifact_path="salida")
        return run.info.run_id


_NIVEL_NUM = {"estable": 0, "moderado": 1, "alto": 2}


def registrar_monitoreo(
    config: Dict[str, Any], meta: Dict[str, Any], reporte: Dict[str, Any] | None,
    ruta_reporte: str | None, inference_run_id: str, airflow_run_id: str,
) -> str:
    """Registra (o actualiza) el run de monitoreo del mes, enlazado al de inferencia.

    Guarda las metricas de las tres dimensiones, el estado del semaforo y el
    reporte como artefacto. Si el monitoreo fallo (``reporte`` es None) el run
    queda con ``estado_monitoreo=fallido`` y sin metricas.

    Args:
        config: Configuracion completa.
        meta: Metadatos de la corrida.
        reporte: Reporte de monitoreo o None si fallo.
        ruta_reporte: Ruta de monitoring_report.json (None si fallo).
        inference_run_id: run_id del run de inferencia (enlace).
        airflow_run_id: Identificador del DAG run.

    Returns:
        run_id del run de monitoreo.
    """
    mlflow = _iniciar_mlflow(config)
    run_id = _buscar_run_por_tag(mlflow, config, "monitoreo", meta["corrida_inf"])
    nombre = f"monitoreo_{meta['mes']}_{meta['corrida_inf']}"
    with mlflow.start_run(run_id=run_id) if run_id else mlflow.start_run(run_name=nombre) as run:
        tags = {**_tags_trazabilidad(meta, airflow_run_id), "etapa": "monitoreo",
                "inference_run_id": inference_run_id}
        if reporte is None:
            tags["estado_monitoreo"] = "fallido"
            mlflow.set_tags(tags)
            return run.info.run_id
        tags.update({"estado_monitoreo": "ok", "estado_general": reporte["estado_general"],
                     "semaforo_datos": reporte["semaforo"]["datos"],
                     "semaforo_calidad_predictiva": reporte["semaforo"]["calidad_predictiva"],
                     "semaforo_tecnologica": reporte["semaforo"]["tecnologica"]})
        mlflow.set_tags(tags)
        d, q, t = reporte["datos"], reporte["calidad_predictiva"], reporte["tecnologica"]
        metricas = {
            "estado_general_num": _NIVEL_NUM[reporte["estado_general"]],
            "datos_nivel_num": _NIVEL_NUM[d["nivel"]],
            "calidad_nivel_num": _NIVEL_NUM[q["nivel"]],
            "tecnologica_nivel_num": _NIVEL_NUM[t["nivel"]],
            "datos_n_variables_alerta": d["n_en_alerta"],
            "datos_n_variables_alto": d["n_alto"],
            "datos_pct_variables_alerta": d["pct_en_alerta"],
            "score_psi": q["score"]["psi"],
            "score_kl": q["score"]["kl"],
            "grupos_psi": q["grupos_vs_referencia"]["psi"],
            "tec_tiempo_total_s": t["tiempo_total_tareas_s"],
            "tec_cpu_pct_max": t["cpu_pct_max"],
            "tec_ram_pct_max": t["ram_pct_max"],
            "tec_n_filas": t["llegada_datos"]["n_filas"],
        }
        if t["llegada_datos"]["variacion_filas_pct"] is not None:
            metricas["tec_variacion_filas_pct"] = t["llegada_datos"]["variacion_filas_pct"]
        if "pct_mismo_decil" in q["transicion_deciles"]:
            metricas["transicion_pct_mismo_decil"] = q["transicion_deciles"]["pct_mismo_decil"]
        mlflow.log_metrics(metricas)
        if ruta_reporte and os.path.exists(ruta_reporte):
            mlflow.log_artifact(ruta_reporte, artifact_path="monitoreo")
        return run.info.run_id


def enlazar_runs(config: Dict[str, Any], inference_run_id: str, monitoring_run_id: str) -> None:
    """Guarda en el run de inferencia el id del run de monitoreo (enlace de vuelta).

    Args:
        config: Configuracion completa.
        inference_run_id: run_id del run de inferencia.
        monitoring_run_id: run_id del run de monitoreo.
    """
    mlflow = _iniciar_mlflow(config)
    mlflow.tracking.MlflowClient().set_tag(inference_run_id, "monitoring_run_id", monitoring_run_id)
