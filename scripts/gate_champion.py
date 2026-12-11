"""Gate del CD (extra de la Seccion 4.4).

Adaptado de scripts/gate_champion.py del repo del profesor (S14): el champion vigente debe
superar el minimo de config.yaml (cd_local.gini_minimo_pct) para que el CD siga.
  --existe : solo responde si hay champion (codigo 0) o no (codigo 2).
Corre dentro del contenedor de Airflow (scripts/cd_local.sh).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mlflow.tracking import MlflowClient  # noqa: E402

from src.inference import cargar_config  # noqa: E402

cfg = cargar_config()
m = cfg["mlflow"]
cliente = MlflowClient(m["tracking_uri"])
try:
    mv = cliente.get_model_version_by_alias(m["modelo_registrado"], m["alias_champion"])
except Exception:
    print("No hay champion registrado: corre el CT (entrenamiento) primero.")
    sys.exit(2 if "--existe" in sys.argv else 1)
if "--existe" in sys.argv:
    sys.exit(0)

auc = cliente.get_run(mv.run_id).data.metrics.get("auc_test")
gini = None if auc is None else round((2 * auc - 1) * 100, 2)
minimo = cfg["cd_local"]["gini_minimo_pct"]
pasa = gini is not None and gini >= minimo
print({"version": int(mv.version), "auc_test": auc, "gini_test_pct": gini, "gini_minimo_pct": minimo, "pasa": pasa})
if not pasa:
    print(f"Gate del CD: Gini {gini} % menor que {minimo} %. El despliegue se detiene.")
    sys.exit(1)
