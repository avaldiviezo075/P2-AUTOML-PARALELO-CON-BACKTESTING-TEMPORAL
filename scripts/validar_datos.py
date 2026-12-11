"""CI con datos reales (extra de la Seccion 4.4: "las pruebas con datos reales").

Adaptado de scripts/validar_datos_drive.py del repo del profesor (S14): baja de la carpeta de
Drive del curso los meses que falten y valida reglas minimas de calidad en cada uno.
Corre dentro de la imagen del proyecto (scripts/ci_local.sh).
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.drive import asegurar_mes  # noqa: E402
from src.inference import cargar_config  # noqa: E402

cfg = cargar_config()
inf = cfg["inference"]
col_mes, col_fecha, col_y = inf["columna_mes"], inf["columna_fecha"], cfg["columna_objetivo"]
meses = cfg["cd_local"]["meses_datos"]

errores, columnas_p1, fechas = [], None, []
for p in meses:
    ruta = asegurar_mes(cfg, p)
    df = pd.read_csv(ruta, low_memory=False)
    e = []
    if columnas_p1 is None:
        columnas_p1 = list(df.columns)
    elif list(df.columns) != columnas_p1:
        e.append("columnas distintas a las de p1")
    if df["key_value"].duplicated().any():
        e.append("clientes duplicados")
    if set(df[col_mes].astype(str)) != {f"p{p}"}:
        e.append(f"{col_mes} distinto de p{p}")
    f = set(df[col_fecha].dropna().astype(int))
    if len(f) != 1:
        e.append(f"{col_fecha} con {len(f)} valores")
    else:
        fechas.append((p, f.pop()))
    if not set(df[col_y].dropna().unique()) <= {0, 1}:
        e.append("target no binario")
    errores += [f"p{p}: {x}" for x in e]
    print(f"p{p}: {len(df):,} filas, {df.shape[1]} columnas {'con errores' if e else 'OK'}")

# Los meses son consecutivos: cada p_fecinformacion es el mes siguiente del anterior
for (p0, f0), (p1, f1) in zip(fechas, fechas[1:]):
    a0, m0 = divmod(f0 // 100, 100)
    a1, m1 = divmod(f1 // 100, 100)
    if (a1 * 12 + m1) - (a0 * 12 + m0) != p1 - p0:
        errores.append(f"p{p0}->p{p1}: fechas {f0} y {f1} no son meses consecutivos")

if errores:
    print("Validacion de datos fallida:\n- " + "\n- ".join(errores))
    sys.exit(1)
print(f"Datos reales validados: p{meses[0]}-p{meses[-1]}")
