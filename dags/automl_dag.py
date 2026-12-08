"""DAG de Airflow para el pipeline AutoML - Venta Financiera.

Parcial P3 — Orquestacion con Apache Airflow.

Tareas (D3: granularidad media, una tarea por etapa del pipeline):
  t1_validar_datos          → compuerta: p1..p5 + p6 presentes (descarga de Drive si faltan)
  t2_preprocesar            → carga, imputa, codifica y escala
  t3_optimizar_hpo          → HPO con Optuna TPE sobre modelos configurados
  t4_entrenar_modelos       → entrenamiento paralelo o secuencial
  t5_backtesting            → evalua candidatos en el mes de referencia p6 (no visto)
  t6_seleccionar_campeon    → GetBestModel() con criterio decay→AUC→GEC
  t7_registrar_experimentos → MLflow: runs, artefactos, tags, compute_logs y alias @champion
  t8_generar_reporte        → imprime resumen y results_summary.json
  t9_comparar_challenger    → Proyecto Final: solo en modo challenger (conf del gatillo),
                              politica de aceptacion vs el champion (monitoreo.challenger)

Decisiones de diseno:
  D3: Una tarea por etapa permite reintentar etapas individuales sin
      repetir todo el pipeline. XCom solo transporta rutas y strings.
  D7: dag_run_id como identificador de corrida garantiza idempotencia.
  D9: schedule=None (ejecucion manual). En prod: '0 1 1 * *'.
"""

from __future__ import annotations

import json
import os
import pickle
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import yaml
from airflow import DAG
from airflow.operators.python import PythonOperator

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _cargar_config(ctx: dict | None = None) -> dict:
    """config.yaml; en modo challenger aplica la ventana de datos del challenger.

    Proyecto Final (fase 5): si el DAG se lanza con
    ``conf = {"modo": "challenger", "mes_comparacion": "pC"}`` (lo hace el
    monitoreo cuando se dispara el gatillo), los meses salen de
    ``monitoreo.challenger.ventana_meses``: entrena p(C-1-v)..p(C-2) y hace el
    backtest en p(C-1). Sin conf, es el entrenamiento normal (p1..p5 / p6).
    """
    ruta = os.path.join(PROJECT_ROOT, "config", "config.yaml")
    with open(ruta, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["input_dir"] = os.path.join(PROJECT_ROOT, cfg.get("input_dir", "data/input"))
    cfg["output_dir"] = os.path.join(PROJECT_ROOT, cfg.get("output_dir", "data/output"))
    cfg["hpo_spaces_path"] = os.path.join(PROJECT_ROOT, "config", "hpo_spaces.yaml")
    conf = (getattr(ctx.get("dag_run"), "conf", None) or {}) if ctx else {}
    if conf.get("modo") == "challenger":
        from src.challenger import ventana_challenger
        cfg.update(ventana_challenger(cfg, conf["mes_comparacion"]))
        cfg["modo"] = "challenger"
        cfg["mes_comparacion"] = conf["mes_comparacion"]
        cfg["origen_gatillo"] = conf.get("origen_gatillo")
        # Gatillo forzado y declarado (enunciado 4.1: "Si los datos no generan una
        # alerta por si solos, se puede forzar el gatillo documentando como y por que")
        cfg["demostracion"] = conf.get("demostracion")
    else:
        cfg["modo"] = "champion"
    return cfg


def _tmp_path(dag_run_id: str, nombre: str) -> str:
    d = f"/tmp/automl_{dag_run_id}"
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, nombre)


def _dump(obj, ruta: str) -> None:
    with open(ruta, "wb") as f:
        pickle.dump(obj, f)


def _load(ruta: str):
    with open(ruta, "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------------------
# Config global para default_args
# ---------------------------------------------------------------------------

_cfg_global = _cargar_config()
_airflow_cfg = _cfg_global.get("airflow", {})

default_args = {
    "owner": "mlops-mcd402",
    "depends_on_past": False,
    "start_date": datetime(2026, 1, 1),
    "retries": _airflow_cfg.get("retries", 2),
    "retry_delay": timedelta(minutes=_airflow_cfg.get("retry_delay_minutes", 3)),
    "email_on_failure": False,
}


# ---------------------------------------------------------------------------
# Tarea 1 — Validacion de datos (compuerta, punto extra)
# ---------------------------------------------------------------------------

def t1_validar_datos(**ctx) -> None:
    """Compuerta: verifica los meses de entrenamiento y el de referencia.

    Proyecto Final: deben existir pN_extrac.csv de periodos_entrenamiento
    (p1..p5) y de periodo_referencia (p6). Si falta alguno se descarga del
    Drive del curso (src/drive.py, logica del profesor). Se verifica que la
    columna objetivo exista y no tenga mas de 95% de nulos.
    """
    import pandas as pd
    from src.drive import asegurar_mes

    cfg = _cargar_config(ctx)
    input_dir = cfg["input_dir"]
    columna_objetivo = cfg.get("columna_objetivo", "target")
    periodos = list(cfg.get("periodos_entrenamiento", [])) + [cfg.get("periodo_referencia", 6)]

    for p in periodos:
        ruta = asegurar_mes(cfg, p)
        df = pd.read_csv(ruta, nrows=500)
        if columna_objetivo not in df.columns:
            raise ValueError(f"[Validacion] Columna '{columna_objetivo}' no encontrada en {ruta}")
        if df[columna_objetivo].isna().mean() > 0.95:
            raise ValueError(f"[Validacion] {ruta}: >95% nulos en '{columna_objetivo}'")
        print(f"[Validacion] p{p}: OK ({os.path.basename(ruta)})")

    print(f"[Validacion] Entrenamiento {cfg.get('periodos_entrenamiento')} | "
          f"referencia p{cfg.get('periodo_referencia')}: datos validados.")
    dag_run_id = ctx["dag_run"].run_id.replace(":", "-").replace("+", "-")
    ctx["ti"].xcom_push(key="dag_run_id", value=dag_run_id)
    ctx["ti"].xcom_push(key="input_dir", value=input_dir)


# ---------------------------------------------------------------------------
# Tarea 2 — Preprocesamiento
# ---------------------------------------------------------------------------

def t2_preprocesar(**ctx) -> None:
    """Ejecuta preprocesamiento completo y persiste datos en /tmp.

    Llama a ejecutar_preprocesamiento() de src/preprocessing.py sin cambios.
    Persiste X_train, X_test, y_train, y_test via pickle para las tareas
    siguientes. Solo rutas viajan por XCom.
    """
    from src.preprocessing import ejecutar_preprocesamiento

    ti = ctx["ti"]
    dag_run_id = ti.xcom_pull(key="dag_run_id", task_ids="validar_datos")
    cfg = _cargar_config(ctx)

    t_inicio = time.time()
    datos = ejecutar_preprocesamiento(cfg)
    t_fin = time.time()

    ruta = _tmp_path(dag_run_id, "datos.pkl")
    _dump(datos, ruta)

    ti.xcom_push(key="ruta_datos", value=ruta)
    ti.xcom_push(key="dag_run_id", value=dag_run_id)
    ti.xcom_push(key="t_preprocesar", value=round(t_fin - t_inicio, 2))
    print(f"[Preprocesamiento] Completado en {t_fin - t_inicio:.1f}s. Datos en: {ruta}")


# ---------------------------------------------------------------------------
# Tarea 3 — HPO con Optuna
# ---------------------------------------------------------------------------

def t3_optimizar_hpo(**ctx) -> None:
    """Ejecuta HPO con Optuna TPE sobre los modelos configurados.

    Llama a ejecutar_hpo() de src/hpo.py. El catalogo optimizado se
    persiste en /tmp para que t4 lo use directamente.
    """
    from src.training import construir_modelos
    from src.hpo import ejecutar_hpo
    from src.registry import configurar_mlflow

    ti = ctx["ti"]
    dag_run_id = ti.xcom_pull(key="dag_run_id", task_ids="validar_datos")
    ruta_datos = ti.xcom_pull(key="ruta_datos", task_ids="preprocesar")
    cfg = _cargar_config(ctx)

    os.environ["AIRFLOW_RUN_ID"] = dag_run_id
    configurar_mlflow(cfg)

    datos = _load(ruta_datos)
    catalogo = construir_modelos(cfg.get("random_seed", 42))

    t_inicio = time.time()
    catalogo = ejecutar_hpo(catalogo, datos["X_train"], datos["y_train"], cfg)
    t_fin = time.time()

    ruta_catalogo = _tmp_path(dag_run_id, "catalogo.pkl")
    _dump(catalogo, ruta_catalogo)

    ti.xcom_push(key="ruta_catalogo", value=ruta_catalogo)
    ti.xcom_push(key="t_hpo", value=round(t_fin - t_inicio, 2))
    print(f"[HPO] Completado en {t_fin - t_inicio:.1f}s.")


# ---------------------------------------------------------------------------
# Tarea 4 — Entrenamiento de modelos
# ---------------------------------------------------------------------------

def t4_entrenar_modelos(**ctx) -> None:
    """Entrena todos los modelos en modo paralelo o secuencial segun config.

    Usa el catalogo ya optimizado por HPO. Persiste resultados en /tmp.
    """
    from src.training import entrenar_y_evaluar
    from src.parallelism import entrenar_paralelo

    ti = ctx["ti"]
    dag_run_id = ti.xcom_pull(key="dag_run_id", task_ids="validar_datos")
    ruta_datos = ti.xcom_pull(key="ruta_datos", task_ids="preprocesar")
    ruta_catalogo = ti.xcom_pull(key="ruta_catalogo", task_ids="optimizar_hiperparametros")
    cfg = _cargar_config(ctx)

    datos = _load(ruta_datos)
    catalogo = _load(ruta_catalogo)

    t_inicio = time.time()
    if cfg.get("parallel", False):
        print("[Entrenamiento] Modo PARALELO activado.")
        resultados, bloque_parallelism = entrenar_paralelo(
            catalogo,
            datos["X_train"], datos["y_train"],
            datos["X_test"], datos["y_test"],
            cfg,
        )
    else:
        print("[Entrenamiento] Modo SECUENCIAL.")
        resultados = entrenar_y_evaluar(
            catalogo,
            datos["X_train"], datos["y_train"],
            datos["X_test"], datos["y_test"],
        )
        bloque_parallelism = None
    t_fin = time.time()

    ruta_resultados = _tmp_path(dag_run_id, "resultados.pkl")
    ruta_parallelism = _tmp_path(dag_run_id, "parallelism.pkl")
    _dump(resultados, ruta_resultados)
    _dump(bloque_parallelism, ruta_parallelism)

    ti.xcom_push(key="ruta_resultados", value=ruta_resultados)
    ti.xcom_push(key="ruta_parallelism", value=ruta_parallelism)
    ti.xcom_push(key="t_entrenamiento", value=round(t_fin - t_inicio, 2))
    print(f"[Entrenamiento] {len(resultados)} modelos entrenados en {t_fin - t_inicio:.1f}s.")


# ---------------------------------------------------------------------------
# Tarea 5 — Backtesting walk-forward
# ---------------------------------------------------------------------------

def t5_backtesting(**ctx) -> None:
    """Evalua candidatos sobre el mes de referencia (p6) sin reentrenarlos.

    Usa el modelo ya entrenado con p1..p5 y las transformaciones del
    preprocesamiento original (sin fit): p6 nunca se vio al entrenar.
    """
    from src.training import _ejecutar_backtesting_candidatos

    ti = ctx["ti"]
    dag_run_id = ti.xcom_pull(key="dag_run_id", task_ids="validar_datos")
    ruta_resultados = ti.xcom_pull(key="ruta_resultados", task_ids="entrenar_modelos")
    ruta_datos = ti.xcom_pull(key="ruta_datos", task_ids="preprocesar")
    cfg = _cargar_config(ctx)

    resultados = _load(ruta_resultados)
    datos = _load(ruta_datos)

    t_inicio = time.time()
    _ejecutar_backtesting_candidatos(
        resultados,
        cfg.get("max_decay_percent", 10.0),
        cfg.get("min_auc_test", 0.55),
        cfg["input_dir"],
        cfg,
        datos,
    )
    t_fin = time.time()

    ruta_resultados_bt = _tmp_path(dag_run_id, "resultados_bt.pkl")
    _dump(resultados, ruta_resultados_bt)

    ti.xcom_push(key="ruta_resultados_bt", value=ruta_resultados_bt)
    ti.xcom_push(key="t_backtesting", value=round(t_fin - t_inicio, 2))
    print(f"[Backtesting] Completado en {t_fin - t_inicio:.1f}s.")


# ---------------------------------------------------------------------------
# Tarea 6 — Seleccion del campeon
# ---------------------------------------------------------------------------

def t6_seleccionar_campeon(**ctx) -> None:
    """Ejecuta GetBestModel() con criterio decay → AUC backtest → GEC.

    Crea el directorio de corrida usando dag_run_id como identificador
    unico (D7: idempotencia). Persiste campeon y directorio en /tmp.
    """
    from src.evaluation import GetBestModel
    from src.registry import crear_directorio_corrida

    ti = ctx["ti"]
    dag_run_id = ti.xcom_pull(key="dag_run_id", task_ids="validar_datos")
    ruta_resultados_bt = ti.xcom_pull(key="ruta_resultados_bt", task_ids="backtesting")
    ruta_datos = ti.xcom_pull(key="ruta_datos", task_ids="preprocesar")
    cfg = _cargar_config(ctx)

    resultados = _load(ruta_resultados_bt)
    datos = _load(ruta_datos)

    campeon = GetBestModel(
        resultados,
        X_test=datos["X_test"],
        y_test=datos["y_test"],
        max_decay_percent=cfg.get("max_decay_percent", 10.0),
        min_auc_test=cfg.get("min_auc_test", 0.55),
        drift_alert_threshold=cfg.get("drift_alert_threshold", 5.0),
        config=cfg,
    )

    # Directorio de corrida con dag_run_id para idempotencia (D7)
    directorio = os.path.join(cfg["output_dir"], dag_run_id)
    os.makedirs(directorio, exist_ok=True)

    # Guardar backtesting_results.json del campeon
    if campeon is not None:
        bt = campeon.get("bloque_backtesting")
        if bt:
            import json as _json
            with open(os.path.join(directorio, "backtesting_results.json"), "w") as f:
                _json.dump(bt, f, indent=4)

    ruta_campeon = _tmp_path(dag_run_id, "campeon.pkl")
    _dump(campeon, ruta_campeon)

    nombre = campeon["nombre"] if campeon else "ninguno"
    ti.xcom_push(key="ruta_campeon", value=ruta_campeon)
    ti.xcom_push(key="directorio", value=directorio)
    ti.xcom_push(key="campeon_nombre", value=nombre)
    print(f"[Seleccion] Campeon: {nombre}  |  Directorio: {directorio}")


# ---------------------------------------------------------------------------
# Tarea 7 — Registro en MLflow y artefactos
# ---------------------------------------------------------------------------

def t7_registrar_experimentos(**ctx) -> None:
    """Guarda modelos, metadata, compute_logs y promueve campeon en MLflow.

    Llama a las funciones de src/registry.py y src/monitoring.py para
    registrar todos los artefactos y logs de computo de la corrida.
    """
    from src.registry import (
        configurar_mlflow, guardar_modelo, guardar_metadata,
        guardar_resumen, promover_campeon,
    )
    from src.monitoring import registrar_log_modelo, guardar_compute_logs
    from src.evaluation import calcular_decay

    ti = ctx["ti"]
    dag_run_id = ti.xcom_pull(key="dag_run_id", task_ids="validar_datos")
    ruta_resultados_bt = ti.xcom_pull(key="ruta_resultados_bt", task_ids="backtesting")
    ruta_campeon = ti.xcom_pull(key="ruta_campeon", task_ids="seleccionar_campeon")
    ruta_parallelism = ti.xcom_pull(key="ruta_parallelism", task_ids="entrenar_modelos")
    directorio = ti.xcom_pull(key="directorio", task_ids="seleccionar_campeon")
    cfg = _cargar_config(ctx)

    os.environ["AIRFLOW_RUN_ID"] = dag_run_id
    configurar_mlflow(cfg)

    resultados = _load(ruta_resultados_bt)
    campeon = _load(ruta_campeon)
    bloque_parallelism = _load(ruta_parallelism)

    nombre_campeon = campeon["nombre"] if campeon else None
    bloque_backtesting = campeon.get("bloque_backtesting") if campeon else None

    for r in resultados:
        r["decay_percent"] = calcular_decay(r["auc_train"], r["auc_test"])
        guardar_modelo(r["modelo"], r["nombre"], directorio)

        performance = {
            "auc_train": round(r["auc_train"], 4),
            "auc_test": round(r["auc_test"], 4),
            "decay_percent": round(r.get("decay_percent", 0.0), 4),
            "training_time_segs": round(r["tiempo_seg"], 4),
        }
        if r["nombre"] == nombre_campeon and campeon:
            if "umbral_optimo" in campeon:
                performance["umbral_decision_optimo"] = round(campeon["umbral_optimo"]["umbral"], 4)
                performance["f1_en_umbral_optimo"] = round(campeon["umbral_optimo"]["f1"], 4)
                performance["tipo_score_umbral"] = campeon["umbral_optimo"].get("tipo_score", "probabilidad")

        guardar_metadata(
            nombre=r["nombre"],
            performance=performance,
            hiperparametros=r["hiperparametros"],
            directorio=directorio,
            hpo=r.get("hpo"),
            parallelism=bloque_parallelism,
            backtesting=r.get("bloque_backtesting"),
            config=cfg,
        )

    guardar_resumen(directorio, campeon, resultados, bloque_parallelism, bloque_backtesting)

    # Compute logs (Seccion 9) — por modelo y por tarea del DAG
    logs_modelos = [
        registrar_log_modelo(r["nombre"], r["tiempo_seg"], directorio)
        for r in resultados
    ]
    t_pre = ti.xcom_pull(key="t_preprocesar", task_ids="preprocesar") or 0
    t_hpo = ti.xcom_pull(key="t_hpo", task_ids="optimizar_hiperparametros") or 0
    t_ent = ti.xcom_pull(key="t_entrenamiento", task_ids="entrenar_modelos") or 0
    t_bt  = ti.xcom_pull(key="t_backtesting", task_ids="backtesting") or 0
    logs_tareas = {
        "preprocesar_s":             t_pre,
        "optimizar_hiperparametros_s": t_hpo,
        "entrenar_modelos_s":         t_ent,
        "backtesting_s":              t_bt,
    }
    guardar_compute_logs(directorio, logs_modelos, logs_tareas)

    # Registrar el campeon de esta corrida con alias @champion (enunciado: aliases)
    if campeon:
        ruta_datos = ti.xcom_pull(key="ruta_datos", task_ids="preprocesar")
        alias = (cfg["mlflow"].get("alias_challenger", "challenger") if cfg["modo"] == "challenger"
                 else cfg["mlflow"].get("alias_champion", "champion"))
        registro = promover_campeon(campeon, _load(ruta_datos), cfg, directorio, alias=alias)
        if registro:
            ti.xcom_push(key="champion_version", value=str(registro["version"]))
            ti.xcom_push(key="alias", value=alias)

    ti.xcom_push(key="directorio", value=directorio)
    print(f"[Registro] Artefactos guardados en: {directorio}")


# ---------------------------------------------------------------------------
# Tarea 8 — Reporte final
# ---------------------------------------------------------------------------

def t8_generar_reporte(**ctx) -> None:
    """Imprime el resumen final de la corrida en los logs de Airflow."""
    import json as _json

    ti = ctx["ti"]
    directorio = ti.xcom_pull(key="directorio", task_ids="registrar_experimentos")
    dag_run_id = ti.xcom_pull(key="dag_run_id", task_ids="validar_datos")

    t_hpo = ti.xcom_pull(key="t_hpo", task_ids="optimizar_hiperparametros") or 0
    t_ent = ti.xcom_pull(key="t_entrenamiento", task_ids="entrenar_modelos") or 0
    t_bt  = ti.xcom_pull(key="t_backtesting", task_ids="backtesting") or 0
    t_pre = ti.xcom_pull(key="t_preprocesar", task_ids="preprocesar") or 0

    ruta_resumen = os.path.join(directorio, "results_summary.json")
    resumen = {}
    if os.path.exists(ruta_resumen):
        with open(ruta_resumen) as f:
            resumen = _json.load(f)

    campeon = resumen.get("champion", "N/A")
    modelos = resumen.get("modelos", [])
    campeon_data = next((m for m in modelos if m["nombre"] == campeon), {})

    lineas = [
        "=" * 60,
        "  REPORTE FINAL — AutoML Venta Financiera",
        "=" * 60,
        f"  DAG Run ID:    {dag_run_id}",
        f"  Campeon:       {campeon}",
        f"  AUC Test:      {campeon_data.get('auc_test', 'N/A')}",
        f"  Decay:         {campeon_data.get('decay_percent', 'N/A')}%",
        f"  Modelos eval.: {len(modelos)}",
        f"  Artefactos:    {directorio}",
        "",
        "  Tiempos por etapa:",
        f"    Preprocesamiento: {t_pre:.1f}s",
        f"    HPO:              {t_hpo:.1f}s",
        f"    Entrenamiento:    {t_ent:.1f}s",
        f"    Backtesting:      {t_bt:.1f}s",
        "=" * 60,
    ]
    print("\n".join(lineas))


# ---------------------------------------------------------------------------
# Tarea 9 — Comparacion champion vs challenger (Proyecto Final, fase 5)
# ---------------------------------------------------------------------------

def t9_comparar_challenger(**ctx) -> None:
    """En modo challenger aplica la politica de aceptacion (monitoreo.challenger).

    En el entrenamiento normal no hace nada.
    """
    from src.challenger import comparar_y_decidir
    cfg = _cargar_config(ctx)
    if cfg["modo"] != "challenger":
        print("[Comparacion] Entrenamiento normal (no es challenger): no aplica.")
        return
    version = ctx["ti"].xcom_pull(key="champion_version", task_ids="registrar_experimentos")
    if not version:
        # El AutoML no dejo candidato valido: el challenger pierde y se libera el gatillo
        from src.inference import cargar_config
        from src.monitoreo import ruta_pendiente
        ruta = ruta_pendiente(cargar_config())
        if os.path.exists(ruta):
            os.remove(ruta)
        print("[Comparacion] pierde: el AutoML no produjo un candidato valido; el champion sigue.")
        return
    decision = comparar_y_decidir(cfg, str(version), ctx["dag_run"].run_id)
    print(f"[Comparacion] {decision['resultado']}: {decision['motivo']}")


# ---------------------------------------------------------------------------
# Definicion del DAG
# ---------------------------------------------------------------------------

with DAG(
    dag_id="automl_venta_financiera",
    default_args=default_args,
    description="Pipeline AutoML: 9 tareas — validar→preprocesar→hpo→entrenar→backtesting→campeon→mlflow→reporte→comparar_challenger",
    schedule=None,
    catchup=False,
    tags=["mlops", "mcd402", "automl", "parcial"],
) as dag:

    tarea1 = PythonOperator(task_id="validar_datos",              python_callable=t1_validar_datos,         provide_context=True)
    tarea2 = PythonOperator(task_id="preprocesar",                python_callable=t2_preprocesar,           provide_context=True)
    tarea3 = PythonOperator(task_id="optimizar_hiperparametros",  python_callable=t3_optimizar_hpo,         provide_context=True)
    tarea4 = PythonOperator(task_id="entrenar_modelos",           python_callable=t4_entrenar_modelos,      provide_context=True)
    tarea5 = PythonOperator(task_id="backtesting",                python_callable=t5_backtesting,           provide_context=True)
    tarea6 = PythonOperator(task_id="seleccionar_campeon",        python_callable=t6_seleccionar_campeon,   provide_context=True)
    tarea7 = PythonOperator(task_id="registrar_experimentos",     python_callable=t7_registrar_experimentos, provide_context=True)
    tarea8 = PythonOperator(task_id="generar_reporte",            python_callable=t8_generar_reporte,       provide_context=True)
    tarea9 = PythonOperator(task_id="comparar_challenger",        python_callable=t9_comparar_challenger,   provide_context=True)

    tarea1 >> tarea2 >> tarea3 >> tarea4 >> tarea5 >> tarea6 >> tarea7 >> tarea8 >> tarea9
