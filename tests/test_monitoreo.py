"""Monitoreo: PSI, semaforo, diagnostico cruzado (enunciado 4.3) y gatillo (D20)."""
import numpy as np
import pandas as pd

from src.drift import calcular_cortes, distribucion_por_cortes, psi
from src.monitoreo import diagnostico_cruzado, evaluar_gatillo, peor_estado, semaforo

rng = np.random.default_rng(42)


def _psi(ref, act):
    cortes = calcular_cortes(ref, 10)
    return psi(distribucion_por_cortes(ref, cortes), distribucion_por_cortes(act, cortes))


def test_psi_misma_distribucion_es_casi_cero():
    assert _psi(rng.normal(0, 1, 20_000), rng.normal(0, 1, 20_000)) < 0.01


def test_psi_detecta_un_corrimiento_fuerte():
    assert _psi(rng.normal(0, 1, 20_000), rng.normal(1.5, 1, 20_000)) > 0.25


def test_semaforo_y_peor_estado():
    assert semaforo(0.05, 0.10, 0.25) == "verde"
    assert semaforo(0.10, 0.10, 0.25) == "ambar"
    assert semaforo(0.30, 0.10, 0.25) == "rojo"
    assert semaforo(None, 0.10, 0.25) == "info"
    assert peor_estado(["verde", "ambar", "info"]) == "ambar"
    assert peor_estado(["verde", "rojo", "ambar"]) == "rojo"


def _lvl(filas):
    return pd.DataFrame([{"indicador": i, "variable": "", "estado": e} for i, e in filas])


def test_diagnostico_cruzado_los_cuatro_casos(cfg):
    sin_drift = _lvl([("psi_score", "verde"), ("psi_ponderado_importancia", "verde")])
    con_drift = _lvl([("psi_score", "ambar"), ("psi_ponderado_importancia", "verde")])
    estable = _lvl([("gini_caida_pts", "verde"), ("oe_global", "ambar")])
    cae = _lvl([("gini_caida_pts", "verde"), ("oe_global", "rojo")])
    assert diagnostico_cruzado(cfg, sin_drift, estable)["caso"] == "sin_drift__estable"
    assert diagnostico_cruzado(cfg, con_drift, estable)["caso"] == "con_drift__estable"
    assert diagnostico_cruzado(cfg, sin_drift, cae)["diagnostico"] == "Concept drift"
    assert diagnostico_cruzado(cfg, con_drift, cae)["caso"] == "con_drift__cae"


def _hist(casos, caida=0.0):
    return {m: {"caso": c, "diagnostico": c, "gini_caida_pts": caida} for m, c in casos.items()}


def test_gatillo_regla_1_confirmacion_en_dos_meses(cfg):
    h = _hist({"p9": "sin_drift__cae", "p10": "sin_drift__cae"})
    d = evaluar_gatillo(cfg, "p11", "m_v1", h, None)
    assert d["disparado"] and d["regla"] == "regla_1_confirmacion"


def test_gatillo_no_dispara_con_un_solo_mes(cfg):
    h = _hist({"p9": "sin_drift__estable", "p10": "sin_drift__cae"})
    assert not evaluar_gatillo(cfg, "p11", "m_v1", h, None)["disparado"]


def test_gatillo_regla_2_caida_de_gini_inmediata(cfg):
    caida = cfg["monitoreo"]["gatillo"]["gini_caida_inmediata_pts"]
    h = _hist({"p9": "sin_drift__estable", "p10": "sin_drift__estable"}, caida=caida + 0.5)
    d = evaluar_gatillo(cfg, "p11", "m_v1", h, None)
    assert d["disparado"] and d["regla"] == "regla_2_caida_gini"


def test_gatillo_regla_3_bloqueado_si_hay_challenger_pendiente(cfg):
    h = _hist({"p9": "sin_drift__cae", "p10": "sin_drift__cae"})
    d = evaluar_gatillo(cfg, "p11", "m_v1", h, {"mes": "p10"})
    assert not d["disparado"] and d["bloqueado"]


def test_gatillo_solo_cuenta_meses_del_mismo_champion(cfg):
    # El mes medido no esta en el historial de este modelo: no hay nada que confirmar
    d = evaluar_gatillo(cfg, "p12", "m_v7", {}, None)
    assert not d["disparado"] and not d["bloqueado"]


def test_importancia_shap_solo_para_boosting():
    """Un modelo que no es XGBoost/LightGBM/CatBoost no tiene SHAP nativo: None."""
    import numpy as np
    import pandas as pd
    from sklearn.tree import DecisionTreeClassifier
    from src.monitoreo import importancia_shap
    X = pd.DataFrame({"a": np.arange(100.0), "b": np.ones(100)})
    m = DecisionTreeClassifier(max_depth=2).fit(X, (X["a"] > 50).astype(int))
    assert importancia_shap(m, X) is None


def test_score_es_la_probabilidad_del_modelo_sin_recalibrar(cfg):
    """El score es predict_proba tal cual; no hay opcion de recalibracion (D10)."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from src.inference import generar_scores
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 3))
    y = (X[:, 0] + rng.normal(size=500) > 1).astype(int)
    m = LogisticRegression().fit(X, y)
    assert "calibracion" not in cfg["inference"]
    assert np.allclose(generar_scores(m, X), m.predict_proba(X)[:, 1])


def test_leads_por_grupo_y_valor_incremental_del_tablero(cfg):
    """Leads gestionados/vendidos por grupo y valor incremental = intentos x (tasa modelo - tasa azar) x valor."""
    from src.monitoreo import leads_por_grupo, valor_negocio
    leads = leads_por_grupo([2, 1, 1, 2, 3], np.array([0, 1, 0, 1, 0]))
    assert leads == {"grupos": [1, 2, 3], "gestionados": [2, 2, 1], "vendidos": [1, 1, 0]}
    rng = np.random.default_rng(1)
    prob = rng.uniform(size=1000)
    y = (rng.uniform(size=1000) < prob).astype(int)
    neg = valor_negocio(cfg, prob, prob, y)
    v = float(cfg["metrica_negocio"]["valor_cliente"])
    esperado = neg["n_top"] * (neg["tasa_top_pct"] - neg["tasa_azar_pct"]) / 100 * v
    assert abs(neg["valor_incremental"] - esperado) < 1.0
    assert neg["ventas_top"] == round(neg["n_top"] * neg["tasa_top_pct"] / 100)


def test_operativo_duplicados_y_reintentos_en_ambar_desde_el_primer_caso(cfg, monkeypatch):
    """Tablero S13: "reintentos y duplicados en ambar desde el primer caso"."""
    import sys
    import types
    # src.monitoring importa psutil (no esta en requirements-ci.txt); aqui no se mide CPU
    monkeypatch.setitem(sys.modules, "psutil", sys.modules.get("psutil") or types.ModuleType("psutil"))
    from src.monitoreo import operativo
    ctx = {"cfg": cfg, "mes": "p99", "modelo": "m_v1", "ref": {"fechas_referencia": {"p6": 20220801}}}
    meta = {"n_filas": 4, "fecha": 20220801}
    col = cfg["inference"]["columna_id"]
    tareas = {"a": {"tiempo_s": 1.0, "intento": 1}, "b": {"tiempo_s": 1.0, "intento": 2}}
    filas = operativo(ctx, meta, {"tareas_dag": tareas}, pd.DataFrame({col: [1, 2, 2, 3]}))
    f = {r["indicador"]: r for r in filas}
    assert f["duplicados_pct"]["valor"] == 25.0 and f["duplicados_pct"]["estado"] == "rojo"
    assert f["reintentos_inferencia"]["valor"] == 1 and f["reintentos_inferencia"]["estado"] == "ambar"
    sin = {r["indicador"]: r for r in operativo(ctx, meta, {"tareas_dag": {"a": {"tiempo_s": 1.0, "intento": 1}}},
                                                 pd.DataFrame({col: [1, 2, 3]}))}
    assert sin["duplicados_pct"]["estado"] == "verde" and sin["reintentos_inferencia"]["estado"] == "verde"
    # Corridas antiguas sin "intento": no se inventa el indicador
    viejo = {r["indicador"] for r in operativo(ctx, meta, {"tareas_dag": {"a": {"tiempo_s": 1.0}}})}
    assert "reintentos_inferencia" not in viejo and "duplicados_pct" not in viejo
