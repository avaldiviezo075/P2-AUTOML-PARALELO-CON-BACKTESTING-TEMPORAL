"""DAG de inferencia mensual - Proyecto Final (fase 2).

Misma forma que el DAG de inferencia del repo del profesor:

  validar_entrada     -> mes pN: lo descarga de Drive si falta, valida la fecha y descarta el target
  cargar_champion     -> version actual del alias @champion en el Model Registry
  preparar_referencia -> referencia del monitoreo sobre p6 (una vez por version del champion)
  preprocesar         -> preprocesador guardado con el champion (solo transform)
  generar_scores      -> probabilidad de compra (predict_proba)
  posprocesar         -> puntuacion y grupo de ejecucion (regla de la P3)
  registrar_mlflow    -> run de inferencia en MLflow + tiempos de las tareas

El mes se recibe con ``--conf '{"mes": "p7"}'``; si no se indica, se usa
``inference.mes`` de config.yaml. Funciona para cualquier pN (p. ej. meses que
el modelo nunca vio). Por XCom solo viajan rutas. La salida queda en
``data/output/inference/<mes>/<corrida_inf>/``; ``corrida_inf`` es determinista
(mes + version del modelo + datos + codigo + config).

  disparar_monitoreo  -> dispara monitoreo_venta_financiera sin esperarlo
                         (wait_for_completion=False), como en el repo del profesor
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
from airflow.operators.trigger_dagrun import TriggerDagRunOperator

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
                # intento: try_number de Airflow (1 = primer intento); el monitoreo cuenta los reintentos
                registro = {"tiempo_s": round(time.time() - t0, 3), **capturar_cpu_ram(),
                            "intento": int(getattr(ctx.get("ti"), "try_number", 1) or 1)}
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

@_monitorizada("validar_entrada")
def t1_validar_entrada(**ctx) -> None:
    """Lee el mes (o lo descarga), valida p_fecinformacion y descarta el target."""
    from src.inference import cargar_mes

    ti = ctx["ti"]
    cfg = _cargar_config()
    mes = _mes_de_la_corrida(ctx, cfg)
    run_id = _run_id(ctx)

    datos = cargar_mes(cfg, mes)
    ruta_df = os.path.join(_tmp_dir(run_id), "mes.pkl")
    _dump(datos["df"], ruta_df)
    meta = {k: datos[k] for k in ("ruta", "data_hash", "n_filas", "fecha")}
    meta["mes"] = mes
    ruta_meta = os.path.join(_tmp_dir(run_id), "meta.json")
    with open(ruta_meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    ti.xcom_push(key="ruta_df", value=ruta_df)
    ti.xcom_push(key="meta", value=ruta_meta)
    ti.xcom_push(key="mes", value=mes)
    print(f"[Inferencia] Mes {mes}: {datos['n_filas']} filas | fecha {datos['fecha']}")


@_monitorizada("cargar_champion")
def t2_cargar_champion(**ctx) -> None:
    """Fija la version de @champion para toda la corrida y crea la carpeta de salida."""
    from src.inference import calcular_corrida_inf, config_hash_archivo, info_champion
    from src.registry import _git_commit

    ti = ctx["ti"]
    cfg = _cargar_config()
    ruta_meta = ti.xcom_pull(key="meta", task_ids="validar_entrada")
    with open(ruta_meta, "r", encoding="utf-8") as f:
        meta = json.load(f)

    champ = info_champion(cfg)
    corrida = calcular_corrida_inf(meta["mes"], f"v{champ['version']}", meta["data_hash"],
                                   _git_commit(), config_hash_archivo())
    carpeta = os.path.join(cfg["inference"]["output_dir"], meta["mes"], corrida)
    os.makedirs(carpeta, exist_ok=True)
    meta.update({"corrida_inf": corrida, "carpeta": carpeta,
                 "model_version": champ["version"], "model_registry_version": champ["version"],
                 "model_name": champ["nombre"], "modelo_registrado": champ["modelo_registrado"],
                 "model_alias": champ["alias"], "model_run_id": champ["run_id"]})
    with open(ruta_meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[Champion] {champ['modelo_registrado']} v{champ['version']} ({champ['nombre']}) "
          f"| corrida_inf={corrida}")


@_monitorizada("preparar_referencia")
def t3_preparar_referencia(**ctx) -> None:
    """Crea la referencia de la version del champion si no existe (idempotente)."""
    from src.inference import cargar_campeon, construir_referencia

    ti = ctx["ti"]
    cfg = _cargar_config()
    with open(ti.xcom_pull(key="meta", task_ids="validar_entrada"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    campeon = cargar_campeon(cfg, version=meta["model_version"])
    resumen = construir_referencia(cfg, campeon)
    print(f"[Referencia] v{meta['model_version']}: AUC p{cfg.get('periodo_referencia')} = "
          f"{resumen['auc_referencia']} | Gini = {resumen['gini_referencia']}")


@_monitorizada("preprocesar")
def t4_preprocesar(**ctx) -> None:
    """Aplica el preprocesador del champion (encoders y scaler ya ajustados)."""
    import joblib
    from src.inference import directorio_referencia, preprocesar_mes

    ti = ctx["ti"]
    cfg = _cargar_config()
    run_id = _run_id(ctx)
    with open(ti.xcom_pull(key="meta", task_ids="validar_entrada"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    df = _load(ti.xcom_pull(key="ruta_df", task_ids="validar_entrada"))
    referencia = joblib.load(os.path.join(directorio_referencia(cfg, meta["model_version"]), "referencia.pkl"))

    X = preprocesar_mes(cfg, df, referencia)
    ruta_x = os.path.join(_tmp_dir(run_id), "X.pkl")
    _dump(X, ruta_x)
    ti.xcom_push(key="ruta_x", value=ruta_x)
    print(f"[Preprocesamiento] X: {X.shape[0]} filas x {X.shape[1]} features")


@_monitorizada("generar_scores")
def t5_generar_scores(**ctx) -> None:
    """Calcula la probabilidad de compra con la version fijada del champion."""
    import joblib
    from src.inference import cargar_campeon, directorio_referencia, generar_scores

    ti = ctx["ti"]
    cfg = _cargar_config()
    run_id = _run_id(ctx)
    with open(ti.xcom_pull(key="meta", task_ids="validar_entrada"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    X = _load(ti.xcom_pull(key="ruta_x", task_ids="preprocesar"))
    referencia = joblib.load(os.path.join(directorio_referencia(cfg, meta["model_version"]), "referencia.pkl"))
    campeon = cargar_campeon(cfg, version=meta["model_version"])

    scores = generar_scores(campeon["modelo"], X)
    ruta_s = os.path.join(_tmp_dir(run_id), "scores.pkl")
    _dump(scores, ruta_s)
    ti.xcom_push(key="ruta_scores", value=ruta_s)
    print(f"[Scores] {len(scores)} clientes | media={scores.mean():.5f} | max={scores.max():.5f}")


@_monitorizada("posprocesar")
def t6_posprocesar(**ctx) -> None:
    """Aplica la regla prescriptiva (P3) y guarda la salida del mes."""
    from src.posprocessing import posprocesar, resumen_grupos

    ti = ctx["ti"]
    cfg = _cargar_config()
    df = _load(ti.xcom_pull(key="ruta_df", task_ids="validar_entrada"))
    scores = _load(ti.xcom_pull(key="ruta_scores", task_ids="generar_scores"))
    with open(ti.xcom_pull(key="meta", task_ids="validar_entrada"), "r", encoding="utf-8") as f:
        meta = json.load(f)

    df_post = posprocesar(df, scores, cfg)
    resumen = resumen_grupos(df_post)

    # Controles: una fila por cliente puntuado y grupos que suman 100 %
    if len(df_post) != meta["n_filas"]:
        raise RuntimeError(f"Clientes puntuados ({len(df_post)}) distinto de las filas del mes ({meta['n_filas']}).")
    if abs(resumen["pct_clientes"].sum() - 100.0) > 1e-3:
        raise RuntimeError("Los grupos de ejecucion no suman 100 %.")

    df_post.to_csv(os.path.join(meta["carpeta"], "scores_clientes.csv"), index=False)
    resumen.to_csv(os.path.join(meta["carpeta"], "resumen_grupos.csv"), index=False)
    print(f"[Posprocesamiento] {len(df_post)} clientes | grupo 1 = "
          f"{resumen.loc[resumen['grupo_ejec_tlv'] == 1, 'pct_clientes'].iloc[0]:.2f} %")


def t7_registrar_mlflow(**ctx) -> None:
    """Guarda meta.json y compute_logs.json en la carpeta y registra el run de inferencia.

    meta.json y los tiempos de las tareas quedan en la carpeta de salida: son el
    insumo del DAG de monitoreo (fase 3), que corre aparte.
    """
    from src.inference import registrar_inferencia
    from src.monitoring import guardar_compute_logs

    ti = ctx["ti"]
    cfg = _cargar_config()
    with open(ti.xcom_pull(key="meta", task_ids="validar_entrada"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    carpeta = meta["carpeta"]
    ruta_resumen = os.path.join(carpeta, "resumen_grupos.csv")

    ruta_tareas = os.path.join(_tmp_dir(_run_id(ctx)), "tareas.json")
    tareas = json.load(open(ruta_tareas, encoding="utf-8")) if os.path.exists(ruta_tareas) else {}
    guardar_compute_logs(carpeta, [], tareas)

    run_inf = registrar_inferencia(cfg, meta, ruta_resumen, ctx["dag_run"].run_id)
    meta["inference_run_id"] = run_inf
    with open(os.path.join(carpeta, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    ti.xcom_push(key="carpeta", value=carpeta)
    print(f"[Registro] inferencia={run_inf} | carpeta={carpeta}")


# ---------------------------------------------------------------------------
# Definicion del DAG
# ---------------------------------------------------------------------------

with DAG(
    dag_id="inferencia_venta_financiera",
    default_args=default_args,
    description="Proyecto Final: inferencia mensual de cualquier pN con el modelo @champion",
    schedule=None,
    catchup=False,
    tags=["mlops", "mcd402", "inferencia", "proyecto-final"],
) as dag:

    validar = PythonOperator(task_id="validar_entrada", python_callable=t1_validar_entrada)
    champion = PythonOperator(task_id="cargar_champion", python_callable=t2_cargar_champion)
    referencia = PythonOperator(task_id="preparar_referencia", python_callable=t3_preparar_referencia)
    prepro = PythonOperator(task_id="preprocesar", python_callable=t4_preprocesar)
    scoring = PythonOperator(task_id="generar_scores", python_callable=t5_generar_scores)
    pospro = PythonOperator(task_id="posprocesar", python_callable=t6_posprocesar)
    registro = PythonOperator(task_id="registrar_mlflow", python_callable=t7_registrar_mlflow)

    # Como en el repo del profesor: la inferencia dispara el monitoreo y no lo espera
    monitoreo = TriggerDagRunOperator(
        task_id="disparar_monitoreo",
        trigger_dag_id="monitoreo_venta_financiera",
        conf={"mes": "{{ ti.xcom_pull(task_ids='validar_entrada', key='mes') }}"},
        wait_for_completion=False,
    )

    validar >> champion >> referencia >> prepro >> scoring >> pospro >> registro >> monitoreo
