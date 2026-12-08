"""Tablero (fase 7): se genera con datos sinteticos del monitoreo y publica solo agregados."""
import copy
import json
import shutil
import sys

import pandas as pd

from conftest import RAIZ
from src.monitoreo import COLUMNAS
from src.tablero import construir_datos, generar_tablero


def _fila(modelo, mes, nivel, dim, ind, valor, estado="verde", variable=""):
    return {"modelo": modelo, "fecha": mes, "nivel": nivel, "dimension": dim, "variable": variable,
            "indicador": ind, "valor": valor, "estado": estado, "accion": "" if estado == "verde" else "Revisar.",
            "medido_en": mes}


def _escenario(cfg, tmp_path, monkeypatch):
    mon, rep = tmp_path / "monitoring", tmp_path / "reports"
    (mon / "challenger").mkdir(parents=True)
    rep.mkdir()
    shutil.copy(f"{RAIZ}/reports/plantilla_tablero.html", rep / "plantilla_tablero.html")
    m1 = "propension_venta_financiera_v1"
    lvl1, lvl2 = [], []
    for i, mes in enumerate(["p7", "p8", "p9"]):
        lvl1 += [_fila(m1, mes, 1, "score", "psi_score", 0.02 * (i + 1)),
                 _fila(m1, mes, 1, "datos_preprocesado", "psi_ponderado_importancia", 0.05 * (i + 1),
                       "ambar" if i == 2 else "verde"),
                 _fila(m1, mes, 1, "datos_preprocesado", "psi", 0.3, "rojo", variable="var_a"),
                 _fila(m1, mes, 1, "operativo", "n_filas", 1000)]
    for mes in ["p7", "p8"]:
        lvl2 += [_fila(m1, mes, 2, "performance", "gini_pct", 60.0),
                 _fila(m1, mes, 2, "performance", "oe_global", 0.75, "rojo"),
                 _fila(m1, mes, 2, "negocio", "valor_incremental_vs_azar", 1000.0, "info")]
    pd.DataFrame(lvl1, columns=COLUMNAS).to_csv(mon / "historico_mon_lvl_1.csv", index=False)
    pd.DataFrame(lvl2, columns=COLUMNAS).to_csv(mon / "historico_mon_lvl_2.csv", index=False)
    json.dump([{"fecha": "2026-12-04T08:19:02", "accion": "aprobar", "version": "1", "champion_saliente": None,
                "responsable": "Nombre Apellido Real", "motivo": "prueba"}],
              open(mon / "challenger" / "historial_champion.json", "w", encoding="utf-8"))
    c = copy.deepcopy(cfg)
    c["monitoreo"]["output_dir"] = str(mon)
    c["inference"]["output_dir"] = str(tmp_path / "inferencia")      # sin corridas: se usa el historico
    c["tablero"]["output_dir"] = str(rep)
    monkeypatch.setitem(sys.modules, "mlflow", None)                  # sin MLflow: estado desde el historial
    monkeypatch.setitem(sys.modules, "mlflow.tracking", None)
    return c, rep


def test_datos_del_tablero_por_niveles(cfg, tmp_path, monkeypatch):
    c, _ = _escenario(cfg, tmp_path, monkeypatch)
    d = construir_datos(c)
    assert d["meses"] == ["p7", "p8", "p9"]
    assert set(d["semaforo"]) == {"control", "performance", "negocio", "operativo"}
    assert d["series_nivel_1"]["p9"]["psi_ponderado_importancia"]["estado"] == "ambar"
    assert d["registry"]["champion"]["version"] == "1"
    # Cada alerta lleva su accion (enunciado 4.5)
    assert d["alertas"] and all(a["accion"] for a in d["alertas"])
    # Analitica: la tendencia creciente del PSI se reporta como alerta preventiva
    assert any(p["indicador"] == "psi_score" for p in d["analitica"]["preventivas"])


def test_html_solo_agregados_y_sin_nombre_del_responsable(cfg, tmp_path, monkeypatch):
    c, rep = _escenario(cfg, tmp_path, monkeypatch)
    ruta = generar_tablero(c)
    html = open(ruta, encoding="utf-8").read()
    assert "__DATOS__" not in html
    assert "Nombre Apellido Real" not in html
    assert c["tablero"]["responsable_publico"] in html
    for columna in ("codunicocli", "key_value", "tip_doc"):
        assert columna not in html


def test_tipo_de_comparacion_gatillo_forzado_o_demostracion(cfg, tmp_path, monkeypatch):
    """Forzado (4.1) = politica real; demostracion = politica distinta a la de config.yaml."""
    c, _ = _escenario(cfg, tmp_path, monkeypatch)
    real = c["monitoreo"]["challenger"]["aceptacion"]
    relajada = {**real, "gini_margen_pts": 0.0, "oe_en_verde": False}
    lados = {"version": "1", "algoritmo": "xgb", "gini_pct": 70.0, "oe_global": 1.0, "ganancia_real_top": 1.0}
    for v, demo, acep in ((2, None, real), (3, "gatillo forzado", real), (4, "politica relajada", relajada)):
        json.dump({"challenger": {**lados, "version": str(v)}, "champion": lados, "demostracion": demo,
                   "politica": {"aceptacion": acep}, "resultado": "pierde", "criterios": {}},
                  open(tmp_path / "monitoring" / "challenger" / f"comparacion_v{v}.json", "w", encoding="utf-8"))
    tipos = {x["version"]: x["tipo"] for x in construir_datos(c)["comparaciones"]}
    assert tipos == {"2": "gatillo", "3": "forzado", "4": "demostracion"}
