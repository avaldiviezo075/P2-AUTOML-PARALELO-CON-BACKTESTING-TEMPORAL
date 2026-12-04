"""Valida que todos los DAG cargan sin errores de importacion (se corre dentro de la imagen).

Mismo patron que tests/validar_dags.py del repo del profesor.
"""
import sys

from airflow.models import DagBag

ESPERADOS = {"automl_venta_financiera", "inferencia_venta_financiera",
             "monitoreo_venta_financiera", "aprobacion_challenger"}

bag = DagBag(dag_folder="dags", include_examples=False)
for archivo, error in bag.import_errors.items():
    print(f"ERROR en {archivo}:\n{error}")
print(f"DAG cargados: {sorted(bag.dag_ids)}")
faltan = ESPERADOS - set(bag.dag_ids)
if faltan:
    print(f"Faltan DAG: {sorted(faltan)}")
if bag.import_errors or faltan:
    sys.exit(1)
