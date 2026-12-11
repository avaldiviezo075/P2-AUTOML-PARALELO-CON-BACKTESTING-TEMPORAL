"""Siguiente mes a procesar en este Airflow (extra de la Seccion 4.4, scripts/cd_local.sh).

Busca el mayor pN con inferencia exitosa en el historial de Airflow y responde p(N+1).
Si todavia no hay ninguna, responde inference.mes de config.yaml. Corre en el contenedor de Airflow.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from airflow.models import DagRun  # noqa: E402
from airflow.utils.session import create_session  # noqa: E402

from src.inference import cargar_config  # noqa: E402

cfg = cargar_config()
with create_session() as s:
    hechos = [int(str((r.conf or {}).get("mes", "p0"))[1:] or 0)
              for r in s.query(DagRun).filter(DagRun.dag_id == "inferencia_venta_financiera",
                                              DagRun.state == "success")]
print(f"p{max(hechos) + 1}" if hechos else cfg["inference"]["mes"])
