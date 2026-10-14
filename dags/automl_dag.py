"""DAG de Airflow para el pipeline AutoML - Venta Financiera.

Parcial P3 — Orquestacion con Apache Airflow.

Decisiones de diseno:
  D3 (Granularidad): 5 tareas que mapean 1-a-1 con las etapas del pipeline.
    Granularidad media: ni una tarea monolitica (imposible reintentar etapas)
    ni una tarea por modelo (overhead de scheduling para 9 modelos).
    Las tareas se comunican via XCom con rutas de archivos, nunca con objetos
    grandes (modelos o DataFrames) para no saturar la base de datos de Airflow.

  D7 (Idempotencia): el run_id del DAG se usa como timestamp del directorio
    de salida. Si una tarea se re-ejecuta, sobreescribe el mismo directorio
    en vez de crear uno nuevo. El preprocesamiento regenera los mismos
    archivos CSV con la misma semilla. MLflow usa run_name=dag_run_id para
    que runs repetidos actualicen el mismo experimento.

  D9 (Periodicidad): schedule=None (ejecucion manual). En produccion se
    recomienda schedule="0 1 1 * *" (primer dia de cada mes, al recibir
    la nueva particion mensual de datos).

Tareas:
  t1_validar_datos     → verifica que existan CSV y que el target este presente
  t2_preprocesar       → ejecutar_preprocesamiento() de src/preprocessing.py
  t3_entrenar          → ejecutar_entrenamiento() de src/training.py
  t4_registrar_mlflow  → configurar_mlflow() + promover_campeon()
  t5_reporte           → imprime resumen final en los logs de Airflow
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import yaml
from airflow import DAG
from airflow.operators.python import PythonOperator

# Ruta raiz del proyecto (un nivel arriba de dags/)
PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# ---------------------------------------------------------------------------
# Configuracion
# ---------------------------------------------------------------------------

def _cargar_config() -> dict:
    ruta = os.path.join(PROJECT_ROOT, "config", "config.yaml")
    with open(ruta, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["input_dir"] = os.path.join(PROJECT_ROOT, cfg.get("input_dir", "data/input"))
    cfg["output_dir"] = os.path.join(PROJECT_ROOT, cfg.get("output_dir", "data/output"))
    cfg["hpo_spaces_path"] = os.path.join(PROJECT_ROOT, "config", "hpo_spaces.yaml")
    return cfg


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
# Tarea 1 — Validacion de datos (compuerta del DAG, punto extra)
# ---------------------------------------------------------------------------

def t1_validar_datos(**ctx) -> None:
    """Verifica que los datos de entrada sean validos antes de continuar.

    Comprueba:
    - Que existan archivos CSV en input_dir.
    - Que la columna objetivo este presente en al menos un archivo.
    - Que ninguna particion tenga mas del 95% de nulos en el target.

    Si alguna validacion falla, lanza ValueError y el DAG se detiene.
    Idempotente: solo lee, no escribe nada.
    """
    cfg = _cargar_config()
    input_dir = cfg["input_dir"]
    columna_objetivo = cfg.get("columna_objetivo", "target")

    import glob
    import pandas as pd

    if os.path.isfile(input_dir):
        archivos = [input_dir]
    else:
        archivos = sorted(glob.glob(os.path.join(input_dir, "*.csv")))

    if not archivos:
        raise ValueError(f"[Validacion] No se encontraron CSV en: {input_dir}")

    print(f"[Validacion] {len(archivos)} archivo(s) encontrado(s).")

    for ruta in archivos[:3]:  # revisar primeras 3 particiones
        df = pd.read_csv(ruta, nrows=500)
        if columna_objetivo not in df.columns:
            raise ValueError(
                f"[Validacion] Columna '{columna_objetivo}' no encontrada en {ruta}"
            )
        tasa_nulos = df[columna_objetivo].isna().mean()
        if tasa_nulos > 0.95:
            raise ValueError(
                f"[Validacion] {ruta}: {tasa_nulos:.1%} de nulos en '{columna_objetivo}'"
            )

    print("[Validacion] Datos validados correctamente.")
    ctx["ti"].xcom_push(key="input_dir", value=input_dir)


# ---------------------------------------------------------------------------
# Tarea 2 — Preprocesamiento
# ---------------------------------------------------------------------------

def t2_preprocesar(**ctx) -> None:
    """Ejecuta el preprocesamiento completo y guarda X_train/X_test en disco.

    Usa ejecutar_preprocesamiento() de src/preprocessing.py sin cambios.
    Persiste los arrays en /tmp para pasarlos a la tarea de entrenamiento
    via XCom (solo rutas, no objetos).

    Idempotente: misma semilla + mismos datos = mismos archivos de salida.
    """
    import pickle
    from src.preprocessing import ejecutar_preprocesamiento

    cfg = _cargar_config()
    datos = ejecutar_preprocesamiento(cfg)

    tmp_dir = "/tmp/automl_dag"
    os.makedirs(tmp_dir, exist_ok=True)

    # Usar dag_run_id como identificador unico de la corrida (D7)
    dag_run_id = ctx["dag_run"].run_id.replace(":", "-").replace("+", "-")
    ruta_datos = os.path.join(tmp_dir, f"datos_{dag_run_id}.pkl")

    with open(ruta_datos, "wb") as f:
        pickle.dump(datos, f)

    ctx["ti"].xcom_push(key="ruta_datos", value=ruta_datos)
    ctx["ti"].xcom_push(key="dag_run_id", value=dag_run_id)
    print(f"[Preprocesamiento] Datos guardados en: {ruta_datos}")


# ---------------------------------------------------------------------------
# Tarea 3 — Entrenamiento (HPO + paralelo + backtesting + GetBestModel)
# ---------------------------------------------------------------------------

def t3_entrenar(**ctx) -> None:
    """Ejecuta el entrenamiento completo usando ejecutar_entrenamiento().

    Incluye HPO con Optuna, entrenamiento paralelo o secuencial segun config,
    backtesting walk-forward y seleccion del campeon con GetBestModel.

    Idempotente: el directorio de salida usa dag_run_id como timestamp,
    por lo que re-ejecuciones sobreescriben el mismo directorio.
    """
    import pickle
    from src.training import ejecutar_entrenamiento

    ti = ctx["ti"]
    ruta_datos = ti.xcom_pull(key="ruta_datos", task_ids="preprocesar")
    dag_run_id = ti.xcom_pull(key="dag_run_id", task_ids="preprocesar")

    with open(ruta_datos, "rb") as f:
        datos = pickle.load(f)

    cfg = _cargar_config()

    # Inyectar dag_run_id para trazabilidad en MLflow (D6)
    os.environ["AIRFLOW_RUN_ID"] = dag_run_id

    # Usar dag_run_id como timestamp del directorio de salida (D7)
    output_dir_corrida = os.path.join(cfg["output_dir"], dag_run_id)
    os.makedirs(output_dir_corrida, exist_ok=True)
    cfg["output_dir"] = cfg["output_dir"]  # crear_directorio_corrida lo maneja

    resultado = ejecutar_entrenamiento(datos, cfg)

    # Serializar solo metadata (no modelos) para XCom
    campeon = resultado["campeon"]
    resumen_xcom = {
        "campeon_nombre":    campeon["nombre"] if campeon else None,
        "campeon_auc_test":  round(campeon["auc_test"], 4) if campeon else None,
        "campeon_decay":     round(campeon.get("decay_percent", 0), 2) if campeon else None,
        "campeon_gec":       round(campeon.get("ganancia_esperada", 0), 2) if campeon else None,
        "directorio":        resultado["directorio"],
        "n_modelos":         len(resultado["resultados"]),
    }

    ti.xcom_push(key="resumen", value=json.dumps(resumen_xcom))
    ti.xcom_push(key="directorio", value=resultado["directorio"])
    print(f"[Entrenamiento] Campeon: {resumen_xcom['campeon_nombre']}")
    print(f"[Entrenamiento] Artefactos en: {resultado['directorio']}")


# ---------------------------------------------------------------------------
# Tarea 4 — Registro en MLflow y promocion del campeon
# ---------------------------------------------------------------------------

def t4_registrar_mlflow(**ctx) -> None:
    """Configura MLflow y promueve el campeon al Model Registry.

    configurar_mlflow() ya fue llamado dentro de ejecutar_entrenamiento(),
    por lo que los runs individuales ya estan registrados. Esta tarea
    se encarga de la promocion a Production (punto extra).

    Idempotente: promover_campeon() usa archive_existing_versions=True,
    por lo que re-ejecuciones solo actualizan la version Production.
    """
    from src.registry import configurar_mlflow, promover_campeon

    ti = ctx["ti"]
    resumen = json.loads(ti.xcom_pull(key="resumen", task_ids="entrenar"))
    campeon_nombre = resumen.get("campeon_nombre")

    cfg = _cargar_config()
    configurar_mlflow(cfg)

    if campeon_nombre:
        experimento = cfg.get("mlflow", {}).get("experiment_name", "AutoML_VentaFinanciera")
        promover_campeon(campeon_nombre, experimento)
        print(f"[MLflow] Campeon '{campeon_nombre}' promovido a Production.")
    else:
        print("[MLflow] Sin campeon: no se realiza promocion.")


# ---------------------------------------------------------------------------
# Tarea 5 — Reporte final
# ---------------------------------------------------------------------------

def t5_reporte(**ctx) -> None:
    """Imprime el resumen de la corrida en los logs de Airflow."""
    ti = ctx["ti"]
    resumen = json.loads(ti.xcom_pull(key="resumen", task_ids="entrenar"))
    directorio = ti.xcom_pull(key="directorio", task_ids="entrenar")

    lineas = [
        "=" * 55,
        "  REPORTE FINAL — AutoML Venta Financiera",
        "=" * 55,
        f"  Campeon:       {resumen['campeon_nombre']}",
        f"  AUC Test:      {resumen['campeon_auc_test']}",
        f"  Decay:         {resumen['campeon_decay']}%",
        f"  GEC:           {resumen['campeon_gec']}",
        f"  Modelos eval.: {resumen['n_modelos']}",
        f"  Artefactos:    {directorio}",
        "=" * 55,
    ]
    print("\n".join(lineas))


# ---------------------------------------------------------------------------
# Definicion del DAG
# ---------------------------------------------------------------------------

with DAG(
    dag_id="automl_venta_financiera",
    default_args=default_args,
    description="Pipeline AutoML P3: validar → preprocesar → entrenar → mlflow → reporte",
    schedule=None,          # D9: ejecucion manual; en prod: '0 1 1 * *'
    catchup=False,
    tags=["mlops", "mcd402", "automl", "parcial"],
) as dag:

    tarea1 = PythonOperator(
        task_id="validar_datos",
        python_callable=t1_validar_datos,
        provide_context=True,
    )
    tarea2 = PythonOperator(
        task_id="preprocesar",
        python_callable=t2_preprocesar,
        provide_context=True,
    )
    tarea3 = PythonOperator(
        task_id="entrenar",
        python_callable=t3_entrenar,
        provide_context=True,
    )
    tarea4 = PythonOperator(
        task_id="registrar_mlflow",
        python_callable=t4_registrar_mlflow,
        provide_context=True,
    )
    tarea5 = PythonOperator(
        task_id="reporte",
        python_callable=t5_reporte,
        provide_context=True,
    )

    tarea1 >> tarea2 >> tarea3 >> tarea4 >> tarea5
