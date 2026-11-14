"""DAG de inferencia mensual - Practica 3 (Secciones 4 y 5).

Procesa un mes por ejecucion con el campeon del parcial, sin reentrenarlo:

  preparar_referencia  -> reconstruye (si no existe) preprocesamiento y referencia
  cargar_datos         -> lee el mes, valida la fecha y descarta el target
  preprocesar_datos    -> mismo preprocesamiento del entrenamiento (solo transform)
  generar_scores       -> probabilidad de compra calibrada del campeon
  posprocesar          -> puntuacion y grupo de ejecucion (regla de la Seccion 5)
  monitorear           -> datos, calidad predictiva sin target y tecnologica (Seccion 7)
  registrar_resultados -> runs enlazados de inferencia y monitoreo en MLflow

El mes se recibe con ``--conf '{"mes": "p7"}'``; si no se indica, se usa
``inference.mes`` de config.yaml. Por XCom solo viajan rutas e identificadores.
La carpeta de salida es ``data/output/inference/<mes>/<corrida_inf>/``; como
``corrida_inf`` es determinista, re-ejecutar un mes reutiliza la misma carpeta.

D11: el monitoreo esta integrado en este DAG. Si falla, los scores del mes ya
quedaron guardados (``posprocesar``) y ``registrar_resultados`` (regla
``all_done``) los registra igualmente, marcando el monitoreo como fallido.
"""

from __future__ import annotations

import json
import os
import pickle
import sys
import time
from datetime import datetime, timedelta
from functools import wraps
from pathlib import Path

import pandas as pd
import yaml
from airflow import DAG
from airflow.operators.python import PythonOperator

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _cargar_config() -> dict:
    """Lee config.yaml con las rutas absolutas (ver src.inference.cargar_config)."""
    from src.inference import cargar_config
    return cargar_config()


def _mes_de_la_corrida(ctx: dict, cfg: dict) -> str:
    """Mes a procesar: ``--conf`` del DAG run o, en su defecto, config.yaml."""
    conf = getattr(ctx["dag_run"], "conf", None) or {}
    return str(conf.get("mes") or cfg["inference"]["mes"])


def _tmp_dir(dag_run_id: str) -> str:
    """Carpeta temporal de la corrida (solo para objetos grandes entre tareas)."""
    d = f"/tmp/inferencia_{dag_run_id}"
    os.makedirs(d, exist_ok=True)
    return d


def _run_id(ctx: dict) -> str:
    return ctx["dag_run"].run_id.replace(":", "-").replace("+", "-")


def _dump(obj, ruta: str) -> None:
    with open(ruta, "wb") as f:
        pickle.dump(obj, f)


def _load(ruta: str):
    with open(ruta, "rb") as f:
        return pickle.load(f)


def _monitorizada(nombre: str):
    """Mide tiempo, CPU y RAM de una tarea y lo acumula en tareas.json de la corrida.

    El registro (insumo del monitoreo tecnologico) queda en la carpeta temporal
    de la corrida; un reintento de la tarea sobreescribe su entrada.
    """
    def decorador(func):
        @wraps(func)
        def envoltura(**ctx):
            from src.monitoring import capturar_cpu_ram
            t0 = time.time()
            try:
                return func(**ctx)
            finally:
                registro = {"tiempo_s": round(time.time() - t0, 3), **capturar_cpu_ram()}
                ruta = os.path.join(_tmp_dir(_run_id(ctx)), "tareas.json")
                datos = {}
                if os.path.exists(ruta):
                    with open(ruta, "r", encoding="utf-8") as f:
                        datos = json.load(f)
                datos[nombre] = registro
                with open(ruta, "w", encoding="utf-8") as f:
                    json.dump(datos, f, indent=2)
        return envoltura
    return decorador


# ---------------------------------------------------------------------------
# default_args desde config.yaml (sin valores fijos en el codigo)
# ---------------------------------------------------------------------------

with open(os.path.join(PROJECT_ROOT, "config", "config.yaml"), "r", encoding="utf-8") as _f:
    _airflow_cfg = yaml.safe_load(_f).get("airflow", {})

default_args = {
    "owner": "mlops-mcd402",
    "depends_on_past": False,
    "start_date": datetime(2026, 1, 1),
    "retries": _airflow_cfg.get("retries", 2),
    "retry_delay": timedelta(minutes=_airflow_cfg.get("retry_delay_minutes", 3)),
    "email_on_failure": False,
}


# ---------------------------------------------------------------------------
# Tareas
# ---------------------------------------------------------------------------

@_monitorizada("preparar_referencia")
def t0_preparar_referencia(**ctx) -> None:
    """Crea la referencia del monitoreo solo si no existe (idempotente)."""
    from src.inference import construir_referencia
    cfg = _cargar_config()
    resumen = construir_referencia(cfg)
    print(f"[Referencia] AUC verificado: {resumen['verificacion_auc']}")


@_monitorizada("cargar_datos")
def t1_cargar_datos(**ctx) -> None:
    """Lee el mes, valida p_fecinformacion, descarta el target y fija la corrida.

    Calcula ``corrida_inf`` (mes + version del modelo + data_hash + git_commit +
    config_hash) y crea su carpeta de salida.
    """
    from src.inference import (cargar_campeon, cargar_mes, calcular_corrida_inf,
                               config_hash_archivo)
    from src.registry import _git_commit

    ti = ctx["ti"]
    cfg = _cargar_config()
    mes = _mes_de_la_corrida(ctx, cfg)
    run_id = _run_id(ctx)

    datos = cargar_mes(cfg, mes)
    campeon = cargar_campeon(cfg)
    corrida = calcular_corrida_inf(mes, campeon["version"], datos["data_hash"],
                                   _git_commit(), config_hash_archivo())
    carpeta = os.path.join(cfg["inference"]["output_dir"], mes, corrida)
    os.makedirs(carpeta, exist_ok=True)

    ruta_df = os.path.join(_tmp_dir(run_id), "mes.pkl")
    _dump(datos["df"], ruta_df)
    meta = {k: datos[k] for k in ("ruta", "data_hash", "n_filas", "fecha")}
    meta.update({"mes": mes, "corrida_inf": corrida, "carpeta": carpeta,
                 "model_version": campeon["version"], "model_origen": campeon["origen"],
                 "model_registry_version": campeon.get("version_registry")})
    with open(os.path.join(_tmp_dir(run_id), "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    ti.xcom_push(key="ruta_df", value=ruta_df)
    ti.xcom_push(key="meta", value=os.path.join(_tmp_dir(run_id), "meta.json"))
    print(f"[Inferencia] Mes {mes}: {datos['n_filas']} filas | corrida_inf={corrida}")


@_monitorizada("preprocesar_datos")
def t2_preprocesar_datos(**ctx) -> None:
    """Aplica el preprocesamiento del entrenamiento (encoders y scaler ya ajustados)."""
    import joblib
    from src.inference import preprocesar_mes

    ti = ctx["ti"]
    cfg = _cargar_config()
    run_id = _run_id(ctx)
    df = _load(ti.xcom_pull(key="ruta_df", task_ids="cargar_datos"))
    referencia = joblib.load(os.path.join(cfg["inference"]["referencia_dir"], "referencia.pkl"))

    X = preprocesar_mes(cfg, df, referencia)
    ruta_x = os.path.join(_tmp_dir(run_id), "X.pkl")
    _dump(X, ruta_x)
    ti.xcom_push(key="ruta_x", value=ruta_x)
    print(f"[Preprocesamiento] X: {X.shape[0]} filas x {X.shape[1]} features")


@_monitorizada("generar_scores")
def t3_generar_scores(**ctx) -> None:
    """Carga el campeon y calcula la probabilidad de compra calibrada."""
    import joblib
    from src.inference import cargar_campeon, generar_scores

    ti = ctx["ti"]
    cfg = _cargar_config()
    run_id = _run_id(ctx)
    X = _load(ti.xcom_pull(key="ruta_x", task_ids="preprocesar_datos"))
    referencia = joblib.load(os.path.join(cfg["inference"]["referencia_dir"], "referencia.pkl"))
    campeon = cargar_campeon(cfg)

    scores = generar_scores(campeon["modelo"], X, referencia["calibrador"])
    ruta_s = os.path.join(_tmp_dir(run_id), "scores.pkl")
    _dump(scores, ruta_s)
    ti.xcom_push(key="ruta_scores", value=ruta_s)
    print(f"[Scores] {len(scores)} clientes | media={scores.mean():.5f} | max={scores.max():.5f}")


@_monitorizada("posprocesar")
def t4_posprocesar(**ctx) -> None:
    """Aplica la regla prescriptiva de la Seccion 5 y guarda la salida del mes."""
    from src.posprocessing import posprocesar, resumen_grupos

    ti = ctx["ti"]
    cfg = _cargar_config()
    df = _load(ti.xcom_pull(key="ruta_df", task_ids="cargar_datos"))
    scores = _load(ti.xcom_pull(key="ruta_scores", task_ids="generar_scores"))
    with open(ti.xcom_pull(key="meta", task_ids="cargar_datos"), "r", encoding="utf-8") as f:
        meta = json.load(f)

    df_post = posprocesar(df, scores, cfg)
    resumen = resumen_grupos(df_post)

    # Controles de la verificacion: una fila por cliente puntuado y grupos que suman 100 %
    if len(df_post) != meta["n_filas"]:
        raise RuntimeError(f"Clientes puntuados ({len(df_post)}) distinto de las filas del mes ({meta['n_filas']}).")
    if abs(resumen["pct_clientes"].sum() - 100.0) > 1e-3:
        raise RuntimeError("Los grupos de ejecucion no suman 100 %.")

    df_post.to_csv(os.path.join(meta["carpeta"], "scores_clientes.csv"), index=False)
    resumen.to_csv(os.path.join(meta["carpeta"], "resumen_grupos.csv"), index=False)
    print(f"[Posprocesamiento] {len(df_post)} clientes | grupo 1 = "
          f"{resumen.loc[resumen['grupo_ejec_tlv'] == 1, 'pct_clientes'].iloc[0]:.2f} %")


@_monitorizada("monitorear")
def t5_monitorear(**ctx) -> None:
    """Calcula las tres dimensiones del monitoreo y guarda monitoring_report.json."""
    from src.inference import monitorear_mes

    ti = ctx["ti"]
    cfg = _cargar_config()
    run_id = _run_id(ctx)
    with open(ti.xcom_pull(key="meta", task_ids="cargar_datos"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    df = _load(ti.xcom_pull(key="ruta_df", task_ids="cargar_datos"))
    X = _load(ti.xcom_pull(key="ruta_x", task_ids="preprocesar_datos"))
    df_post = pd.read_csv(os.path.join(meta["carpeta"], "scores_clientes.csv"))
    with open(os.path.join(cfg["inference"]["referencia_dir"], "referencia_resumen.json"), "r", encoding="utf-8") as f:
        resumen_ref = json.load(f)
    ruta_tareas = os.path.join(_tmp_dir(run_id), "tareas.json")
    tareas = json.load(open(ruta_tareas, encoding="utf-8")) if os.path.exists(ruta_tareas) else {}

    ruta_reporte = os.path.join(meta["carpeta"], "monitoring_report.json")
    if os.path.exists(ruta_reporte):
        os.remove(ruta_reporte)  # un reporte viejo no debe pasar por el de este intento
    reporte = monitorear_mes(cfg, meta["mes"], meta, df, X, df_post, resumen_ref, tareas)
    with open(ruta_reporte, "w", encoding="utf-8") as f:
        json.dump(reporte, f, indent=2)
    print(f"[Monitoreo] {meta['mes']}: estado general = {reporte['estado_general']} {reporte['semaforo']}")


def t6_registrar_resultados(**ctx) -> None:
    """Guarda compute_logs.json y registra los runs enlazados de inferencia y monitoreo.

    Corre aunque falle el monitoreo (D11): los scores no se bloquean. Si lo que
    falto fue la propia inferencia, la tarea falla para que no quede un run vacio.
    """
    from src.inference import enlazar_runs, registrar_inferencia, registrar_monitoreo
    from src.monitoring import guardar_compute_logs

    ti = ctx["ti"]
    cfg = _cargar_config()
    ruta_meta = ti.xcom_pull(key="meta", task_ids="cargar_datos")
    if not ruta_meta or not os.path.exists(ruta_meta):
        raise RuntimeError("La inferencia no genero resultados que registrar (cargar_datos no termino).")
    with open(ruta_meta, "r", encoding="utf-8") as f:
        meta = json.load(f)
    carpeta = meta["carpeta"]
    ruta_resumen = os.path.join(carpeta, "resumen_grupos.csv")
    if not os.path.exists(os.path.join(carpeta, "scores_clientes.csv")) or not os.path.exists(ruta_resumen):
        raise RuntimeError("Faltan los scores o el resumen por grupo: la inferencia no termino.")

    ruta_tareas = os.path.join(_tmp_dir(_run_id(ctx)), "tareas.json")
    tareas = json.load(open(ruta_tareas, encoding="utf-8")) if os.path.exists(ruta_tareas) else {}
    guardar_compute_logs(carpeta, [], tareas)

    monitoreo_ok = ctx["dag_run"].get_task_instance("monitorear").state == "success"
    ruta_reporte = os.path.join(carpeta, "monitoring_report.json")
    reporte = None
    if monitoreo_ok and os.path.exists(ruta_reporte):
        with open(ruta_reporte, "r", encoding="utf-8") as f:
            reporte = json.load(f)
    else:
        print("[Registro] El monitoreo no termino: se registra la inferencia y el monitoreo como fallido.")

    airflow_run_id = ctx["dag_run"].run_id
    run_inf = registrar_inferencia(cfg, meta, ruta_resumen, airflow_run_id)
    run_mon = registrar_monitoreo(cfg, meta, reporte, ruta_reporte if reporte else None, run_inf, airflow_run_id)
    enlazar_runs(cfg, run_inf, run_mon)
    print(f"[Registro] inferencia={run_inf} | monitoreo={run_mon} | carpeta={carpeta}")


# ---------------------------------------------------------------------------
# Definicion del DAG
# ---------------------------------------------------------------------------

with DAG(
    dag_id="inferencia_venta_financiera",
    default_args=default_args,
    description="Practica 3: inferencia mensual con el campeon del parcial (sin reentrenar)",
    schedule=None,
    catchup=False,
    tags=["mlops", "mcd402", "inferencia", "p3"],
) as dag:

    tarea0 = PythonOperator(task_id="preparar_referencia", python_callable=t0_preparar_referencia)
    tarea1 = PythonOperator(task_id="cargar_datos", python_callable=t1_cargar_datos)
    tarea2 = PythonOperator(task_id="preprocesar_datos", python_callable=t2_preprocesar_datos)
    tarea3 = PythonOperator(task_id="generar_scores", python_callable=t3_generar_scores)
    tarea4 = PythonOperator(task_id="posprocesar", python_callable=t4_posprocesar)
    tarea5 = PythonOperator(task_id="monitorear", python_callable=t5_monitorear)
    tarea6 = PythonOperator(task_id="registrar_resultados", python_callable=t6_registrar_resultados,
                            trigger_rule="all_done")

    tarea0 >> tarea1 >> tarea2 >> tarea3 >> tarea4 >> tarea5 >> tarea6
