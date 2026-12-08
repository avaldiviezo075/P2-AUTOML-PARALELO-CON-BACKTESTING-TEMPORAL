"""DAG de aprobacion del challenger y reversion - Proyecto Final (fase 6).

Enunciado (CD/CT): "quien aprueba el reemplazo y en que punto, y como se
revierte ... se demuestra con los DAG del proyecto (por ejemplo, un DAG de
aprobacion del challenger que la persona responsable dispara ...)". El modo de
aprobacion se declara en config.yaml (``monitoreo.challenger.modo_aprobacion``).

Lo dispara la persona responsable en Airflow (/dags/aprobacion_challenger/trigger,
caja "Configuration JSON"; el boton del tablero abre esa pagina) con:

  {"accion": "aprobar",  "version": "3", "responsable": "...", "motivo": "..."}
  {"accion": "rechazar", "version": "3", "responsable": "...", "motivo": "..."}
  {"accion": "revertir", "responsable": "...", "motivo": "..."}

  validar_solicitud -> ejecutar_accion -> generar_tablero (fase 7)

* aprobar  : solo un challenger que GANO la politica de aceptacion (doble check
             humano, clase 13). @champion pasa a la version; la saliente queda
             en @champion_anterior.
* rechazar : se quita @challenger y se libera el gatillo.
* revertir : @champion vuelve a @champion_anterior (un paso, sin reentrenar).

Cada accion queda en MLflow (run etapa=cd_aprobacion, tags en el Registry) y en
data/monitoring/challenger/historial_champion.json.
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.operators.python import PythonOperator

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

ACCIONES = ("aprobar", "rechazar", "revertir")


def _solicitud(ctx: dict) -> dict:
    conf = dict(getattr(ctx["dag_run"], "conf", None) or {})
    return {"accion": str(conf.get("accion", "")).strip().lower(),
            "version": str(conf["version"]) if conf.get("version") not in (None, "") else None,
            "responsable": str(conf.get("responsable", "")).strip(),
            "motivo": str(conf.get("motivo", "")).strip()}


def t_validar_solicitud(**ctx) -> None:
    """Compuerta: accion valida, responsable identificado y version cuando corresponde."""
    s = _solicitud(ctx)
    if s["accion"] not in ACCIONES:
        raise ValueError(f"accion debe ser una de {ACCIONES}; llego '{s['accion']}'.")
    if not s["responsable"]:
        raise ValueError("Falta 'responsable': toda aprobacion, rechazo o reversion tiene un responsable.")
    if s["accion"] in ("aprobar", "rechazar") and not s["version"]:
        raise ValueError(f"'{s['accion']}' necesita 'version'.")
    print(f"[Aprobacion] Solicitud valida: {s}")


def t_ejecutar_accion(**ctx) -> None:
    from src.challenger import aprobar, rechazar, revertir
    from src.inference import cargar_config
    cfg = cargar_config()
    s = _solicitud(ctx)
    if s["accion"] == "aprobar":
        evento = aprobar(cfg, s["version"], s["responsable"], s["motivo"])
    elif s["accion"] == "rechazar":
        evento = rechazar(cfg, s["version"], s["responsable"], s["motivo"])
    else:
        evento = revertir(cfg, s["responsable"], s["motivo"])
    print(f"[Aprobacion] {evento}")


def t_generar_tablero(**ctx) -> None:
    """Fase 7: el tablero refleja el nuevo estado del Registry y el historial del CD."""
    from src.inference import cargar_config
    from src.tablero import generar_tablero
    generar_tablero(cargar_config())


default_args = {
    "owner": "mlops-mcd402",
    "depends_on_past": False,
    "start_date": datetime(2026, 1, 1),
    "retries": 0,  # una decision humana no se reintenta sola
    "retry_delay": timedelta(minutes=1),
    "email_on_failure": False,
}

with DAG(
    dag_id="aprobacion_challenger",
    default_args=default_args,
    description="Proyecto Final: aprobacion manual del challenger, rechazo y reversion del champion",
    schedule=None,
    catchup=False,
    tags=["mlops", "mcd402", "cd", "proyecto-final"],
) as dag:
    validar = PythonOperator(task_id="validar_solicitud", python_callable=t_validar_solicitud)
    ejecutar = PythonOperator(task_id="ejecutar_accion", python_callable=t_ejecutar_accion)
    tablero = PythonOperator(task_id="generar_tablero", python_callable=t_generar_tablero)
    validar >> ejecutar >> tablero
