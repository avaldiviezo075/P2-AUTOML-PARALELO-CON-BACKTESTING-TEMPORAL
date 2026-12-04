"""Inferencia mensual con el modelo @champion (Proyecto Final, fase 2).

El modelo se carga del Model Registry de MLflow por alias
(``models:/<modelo_registrado>@champion``), igual que ``load_champion`` del repo
del profesor. El preprocesador (encoders, scaler y variables) se descarga del
mismo run del champion, asi la inferencia aplica exactamente la transformacion
del entrenamiento sin volver a entrenarla. La referencia del monitoreo se
construye sobre el mes de referencia (p6) una vez por version del champion.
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
    for clave in ("output_dir", "referencia_dir"):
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

def _configurar_tracking(config: Dict[str, Any]):
    """Apunta MLflow al servidor (MLFLOW_TRACKING_URI de docker-compose o config.yaml)."""
    import mlflow
    uri = os.environ.get("MLFLOW_TRACKING_URI") or config.get("mlflow", {}).get("tracking_uri")
    if uri:
        mlflow.set_tracking_uri(uri)
    return mlflow


def info_champion(config: Dict[str, Any]) -> Dict[str, Any]:
    """Version del modelo que tiene hoy el alias @champion (sin cargar el modelo).

    Returns:
        ``modelo_registrado``, ``alias``, ``version``, ``run_id`` y ``nombre``
        (algoritmo, tag de la version).
    """
    from mlflow.tracking import MlflowClient
    _configurar_tracking(config)
    mcfg = config.get("mlflow", {})
    nombre_reg = mcfg.get("modelo_registrado", "propension_venta_financiera")
    alias = mcfg.get("alias_champion", "champion")
    mv = MlflowClient().get_model_version_by_alias(nombre_reg, alias)
    return {"modelo_registrado": nombre_reg, "alias": alias, "version": str(mv.version),
            "run_id": mv.run_id, "nombre": (mv.tags or {}).get("algoritmo", "desconocido")}


def cargar_campeon(config: Dict[str, Any], version: str | None = None) -> Dict[str, Any]:
    """Carga el champion del Model Registry con su preprocesador y su referencia.

    Misma logica que ``load_champion`` del repo del profesor. Si se indica
    ``version``, se carga esa version exacta (asi todas las tareas de una misma
    corrida usan el mismo modelo aunque el alias se mueva a mitad de camino).

    Args:
        config: Configuracion completa.
        version: Version fija del modelo registrado; None = la del alias @champion.

    Returns:
        Diccionario con ``modelo``, ``preprocesador``, ``referencia_bt`` y los
        datos de :func:`info_champion`.
    """
    mlflow = _configurar_tracking(config)
    import mlflow.sklearn
    from mlflow.tracking import MlflowClient
    info = info_champion(config)
    if version is not None and str(version) != info["version"]:
        mv = MlflowClient().get_model_version(info["modelo_registrado"], str(version))
        info.update({"version": str(mv.version), "run_id": mv.run_id,
                     "nombre": (mv.tags or {}).get("algoritmo", "desconocido")})
    modelo = mlflow.sklearn.load_model(f"models:/{info['modelo_registrado']}/{info['version']}")
    ruta_prep = mlflow.artifacts.download_artifacts(
        run_id=info["run_id"], artifact_path="preprocesador/preprocesador.pkl")
    ruta_ref = mlflow.artifacts.download_artifacts(
        run_id=info["run_id"], artifact_path="referencia/backtesting_referencia.json")
    with open(ruta_ref, "r", encoding="utf-8") as f:
        referencia_bt = json.load(f)
    print(f"[Inferencia] Champion {info['modelo_registrado']} v{info['version']} "
          f"({info['nombre']}, run {info['run_id'][:8]}) cargado por alias @{info['alias']}.")
    return {**info, "modelo": modelo, "preprocesador": joblib.load(ruta_prep),
            "referencia_bt": referencia_bt, "origen": "registry", "hash_modelo": info["run_id"]}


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


def ajustar_calibrador(log_odds: np.ndarray, y: np.ndarray, metodo: str = "isotonica") -> Dict[str, Any]:
    """Ajusta la calibracion del score sobre el mes de referencia (los pesos del modelo no cambian).

    Metodos (guia de calibracion de scikit-learn que cita el enunciado):

    * ``"isotonica"`` (Proyecto Final, actualiza D10): regresion isotonica sobre el
      log-odds. Corrige la forma de la curva (O/E = 1 por decil en la referencia).
      En la P3 se descarto por crear empates; con ``lda`` se verifico que mantiene
      los 10 deciles del score (prueba del 2026-12-03 en p6).
    * ``"platt"`` (P3, D10): sigmoide sobre ``arcsinh(log_odds)`` estandarizado,
      pensada para las colas extremas del log-odds de GaussianNB.

    Args:
        log_odds: Log-odds del modelo en un conjunto con target conocido.
        y: Target binario correspondiente.
        metodo: ``"isotonica"`` o ``"platt"`` (``inference.calibracion`` de config.yaml).

    Returns:
        Diccionario serializable con el metodo y sus parametros.
    """
    lo = np.asarray(log_odds, dtype=float)
    if metodo == "isotonica":
        from sklearn.isotonic import IsotonicRegression
        iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-6, y_max=1 - 1e-6).fit(lo, y)
        return {"metodo": "isotonica", "x": [float(v) for v in iso.X_thresholds_],
                "y": [float(v) for v in iso.y_thresholds_]}
    t = np.arcsinh(lo)
    mu = float(np.mean(t))
    sd = float(np.std(t)) or 1.0
    z = ((t - mu) / sd).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, max_iter=1000)
    lr.fit(z, y)
    return {"metodo": "platt", "mu": mu, "sd": sd, "a": float(lr.coef_[0][0]), "b": float(lr.intercept_[0])}


def aplicar_calibrador(log_odds: np.ndarray, calibrador: Dict[str, Any]) -> np.ndarray:
    """Convierte log-odds en probabilidad de compra con el calibrador ajustado.

    La isotonica se aplica con interpolacion lineal entre sus umbrales (igual que
    ``IsotonicRegression.predict``) y recorta fuera del rango visto.

    Args:
        log_odds: Log-odds del modelo.
        calibrador: Salida de ``ajustar_calibrador``.

    Returns:
        Probabilidades en [0, 1].
    """
    lo = np.asarray(log_odds, dtype=float)
    if calibrador.get("metodo") == "isotonica":
        return np.interp(lo, calibrador["x"], calibrador["y"])
    t = np.arcsinh(lo)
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


def directorio_referencia(config: Dict[str, Any], version: str) -> str:
    """Carpeta de la referencia de una version del champion (referencia/v<N>)."""
    return os.path.join(config["inference"]["referencia_dir"], f"v{version}")


def construir_referencia(config: Dict[str, Any], campeon: Dict[str, Any], forzar: bool = False) -> Dict[str, Any]:
    """Construye la referencia del monitoreo sobre el mes de referencia (p6).

    Pasos:
      1. Lee p6 completo (con target) y le aplica el preprocesador del champion.
      2. Verifica que el AUC del champion en p6 sea el del backtesting guardado
         en su run de MLflow (si no coincide, se detiene: algo cambio).
      3. Ajusta la calibracion Platt con p6 (mes con target conocido, no usado
         en el entrenamiento).
      4. Guarda cortes y distribuciones de referencia (crudo, preprocesado,
         score y grupos), volumen y fecha de p6, y los scores de p6 por cliente
         (base de la matriz de migracion del primer mes de produccion).

    Es idempotente: una referencia por version del champion; si ya existe y
    ``forzar`` es False, solo la lee.

    Args:
        config: Configuracion completa (salida de ``cargar_config``).
        campeon: Salida de :func:`cargar_campeon`.
        forzar: Si es True, reconstruye aunque ya exista.

    Returns:
        Resumen de la referencia (el mismo que se guarda en referencia_resumen.json).
    """
    from src.drive import asegurar_mes
    from src.monitoring import contar_filas_csv
    from src.posprocessing import calcular_puntuacion

    inf = config["inference"]
    mon = config["monitoreo_drift"]
    ref_dir = directorio_referencia(config, campeon["version"])
    ruta_json = os.path.join(ref_dir, "referencia_resumen.json")
    ruta_pkl = os.path.join(ref_dir, "referencia.pkl")
    if os.path.exists(ruta_json) and os.path.exists(ruta_pkl) and not forzar:
        with open(ruta_json, "r", encoding="utf-8") as f:
            return json.load(f)

    os.makedirs(ref_dir, exist_ok=True)
    objetivo = config.get("columna_objetivo", "target")
    prep = campeon["preprocesador"]
    features: List[str] = prep["features"]
    categoricas: List[str] = prep.get("columnas_categoricas", [])
    n_cortes = int(mon.get("n_cortes", 10))
    otros = mon.get("categoria_otros", "Otros")
    # Mes de referencia de ESTA version (p6 para el champion original; un challenger
    # trae el suyo en backtesting_referencia.json). Respaldo: config.periodo_referencia.
    periodo = int(campeon.get("referencia_bt", {}).get("periodo_referencia")
                  or config.get("periodo_referencia", 6))
    mes_ref = f"p{periodo}"
    modelo = campeon["modelo"]

    # 1. Mes de referencia completo, con target
    ruta_ref = asegurar_mes(config, periodo)
    raw = pd.read_csv(ruta_ref)
    y_ref = raw[objetivo].astype(int).to_numpy()
    X_ref = preprocesar_mes(config, raw.drop(columns=[objetivo]), prep)

    # 2. Verificacion contra el backtesting del entrenamiento
    auc_ref = calcular_auc(modelo, X_ref, y_ref)
    auc_bt = campeon["referencia_bt"].get("auc_referencia")
    tol = float(inf.get("tolerancia_auc", 0.001))
    verificacion = {"auc_referencia_inferencia": round(auc_ref, 6), "auc_referencia_entrenamiento": auc_bt,
                    "tolerancia": tol,
                    "coincide": bool(auc_bt is not None and abs(auc_ref - auc_bt) <= tol)}
    print(f"[Referencia] Verificacion AUC en {mes_ref}: {verificacion}")
    if not verificacion["coincide"]:
        raise RuntimeError(f"El AUC del champion en {mes_ref} no coincide con el del entrenamiento: {verificacion}")

    # 3. Calibracion sobre p6 (inference.calibracion: isotonica | platt)
    lo_ref = obtener_log_odds(modelo, X_ref)
    calibrador = ajustar_calibrador(lo_ref, y_ref, inf.get("calibracion", "isotonica"))
    prob_ref = aplicar_calibrador(lo_ref, calibrador)
    prob_modelo_ref = obtener_puntajes(modelo, X_ref)[0]

    # 4. Perfiles de referencia
    raw_ref = raw[features]
    perfil_crudo = {c: _perfil_variable(raw_ref[c], c in categoricas, n_cortes, otros) for c in features}
    perfil_prep = {c: _perfil_variable(X_ref[c], c in categoricas, n_cortes, otros) for c in features}
    cortes_score = calcular_cortes(prob_ref, n_cortes)
    perfil_score = {"cortes": cortes_score,
                    "dist": [float(x) for x in distribucion_por_cortes(prob_ref, cortes_score)]}
    diagnostico_score = {
        "n_filas_referencia": int(len(X_ref)),
        "filas_por_mes": {mes_ref: int(len(X_ref))},
        "tasa_target_pct": round(float(y_ref.mean() * 100), 4),
        "prob_media_pct": round(float(prob_ref.mean() * 100), 4),
        "prob_modelo_pct_extremos": round(float(np.mean((prob_modelo_ref < 1e-3) | (prob_modelo_ref > 1 - 1e-3)) * 100), 2),
        "score_calibrado_valores_unicos": int(pd.Series(prob_ref).nunique()),
        "score_calibrado_cortes_unicos": len(cortes_score),
        "score_calibrado_min": float(prob_ref.min()),
        "score_calibrado_max": float(prob_ref.max()),
    }

    # Grupos de ejecucion de la referencia (cortes de puntuacion fijos)
    dist_ge = config["posprocesamiento"]["dist_ge"]
    n_grupos = len(dist_ge) - 1
    punt_ref = calcular_puntuacion(raw, prob_ref, config)["puntuacion_tlv"].to_numpy()
    cortes_punt = [float(c) for c in np.quantile(punt_ref, dist_ge[1:-1])]
    grupos_ref = asignar_grupos_referencia(punt_ref, cortes_punt, n_grupos)
    perfil_grupos = {"cortes_puntuacion": cortes_punt,
                     "dist": proporciones_enteros(grupos_ref, list(range(1, n_grupos + 1)))}

    volumen = {mes_ref: contar_filas_csv(ruta_ref)}
    fechas = {mes_ref: int(raw[inf["columna_fecha"]].iloc[0])}

    # Scores de p6 por cliente (matriz de migracion del primer mes de produccion)
    pd.DataFrame({inf["columna_id"]: raw[inf["columna_id"]].to_numpy(), "prob": prob_ref}).to_csv(
        os.path.join(ref_dir, f"scores_{mes_ref}.csv"), index=False)

    resumen = {
        "meses_referencia": [mes_ref],
        "grupos": perfil_grupos,
        "volumen_filas": volumen,
        "fechas_referencia": fechas,
        "n_cortes": n_cortes,
        "modelo": {k: campeon[k] for k in ("modelo_registrado", "alias", "version", "run_id", "nombre")},
        "verificacion_auc": verificacion,
        "auc_referencia": round(auc_ref, 6),
        "gini_referencia": round(2 * auc_ref - 1, 6),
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
    joblib.dump({"features": features, "encoders": prep["encoders"], "escalador": prep["escalador"],
                 "calibrador": calibrador, "meses_referencia": [mes_ref],
                 "version": campeon["version"]}, ruta_pkl)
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
    from src.drive import asegurar_mes
    inf = config["inference"]
    ruta = asegurar_mes(config, _numero_mes(mes))  # si falta, se descarga del Drive del curso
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
                         "model_name": meta.get("model_name", "desconocido"),
                         "modelo_registrado": meta.get("modelo_registrado", ""),
                         "model_alias": meta.get("model_alias", ""),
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
