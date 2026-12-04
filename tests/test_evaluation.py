"""GetBestModel (D8 actualizada): decay como filtro, mayor avg_auc_backtest, desempate por GEC."""
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from src.evaluation import GetBestModel, calcular_decay

rng = np.random.default_rng(0)
X = rng.normal(size=(2000, 3))
y = (X[:, 0] + rng.normal(scale=0.8, size=2000) > 0.8).astype(int)
BUENO = LogisticRegression().fit(X, y)                 # usa la variable informativa
DEBIL = LogisticRegression().fit(X[:, [2]], y)         # solo ruido


class SoloRuido:
    """Envuelve DEBIL para que reciba la matriz completa."""
    def predict_proba(self, M):
        return DEBIL.predict_proba(M[:, [2]])


def _cand(nombre, auc_bt, decay_bt=1.0, auc_train=0.80, auc_test=0.78, drift=False, modelo=BUENO):
    return {"nombre": nombre, "modelo": modelo, "auc_train": auc_train, "auc_test": auc_test,
            "bloque_backtesting": {"avg_auc_backtest": auc_bt, "avg_decay_pct": decay_bt, "drift_severo": drift}}


def _elegir(cands, cfg):
    return GetBestModel(cands, X, y, max_decay_percent=10.0, min_auc_test=0.55, config=cfg)


def test_decay_por_formula():
    assert calcular_decay(0.80, 0.72) == pytest.approx(10.0)


def test_gana_el_mayor_auc_de_backtesting(cfg):
    c = _elegir([_cand("a", 0.70, decay_bt=-2.0), _cand("b", 0.74, decay_bt=3.0)], cfg)
    # Antes de D8 ganaba "a" por menor decay; ahora gana el mayor AUC fuera de tiempo
    assert c["nombre"] == "b"


def test_el_decay_filtra_antes_de_ordenar(cfg):
    sobreajustado = _cand("sobreajustado", 0.90, auc_train=0.99, auc_test=0.80)   # decay > 10 %
    assert _elegir([sobreajustado, _cand("estable", 0.72)], cfg)["nombre"] == "estable"


def test_auc_test_minimo(cfg):
    assert _elegir([_cand("malo", 0.60, auc_train=0.54, auc_test=0.53)], cfg) is None


def test_empate_de_auc_lo_desempata_la_ganancia_esperada(cfg, monkeypatch):
    # Se fija la GEC de cada candidato para probar la regla de desempate (P3 D4), no la metrica
    import src.evaluation as ev
    gec = {id(BUENO): 100.0, "ruido": 300.0}
    monkeypatch.setattr(ev, "calcular_ganancia_esperada",
                        lambda modelo, *a, **k: gec["ruido"] if isinstance(modelo, SoloRuido) else gec[id(BUENO)])
    c = _elegir([_cand("menor_gec", 0.75), _cand("mayor_gec", 0.75, modelo=SoloRuido())], cfg)
    assert c["nombre"] == "mayor_gec"
    # Sin empate, la GEC no cambia el orden: manda el AUC de backtesting
    c = _elegir([_cand("menor_gec", 0.76), _cand("mayor_gec", 0.75, modelo=SoloRuido())], cfg)
    assert c["nombre"] == "menor_gec"


def test_drift_severo_pasa_al_siguiente(cfg):
    c = _elegir([_cand("con_drift", 0.80, drift=True), _cand("sano", 0.72)], cfg)
    assert c["nombre"] == "sano" and "drift severo" in c["razon_cambio_campeon"]


def test_todos_con_drift_severo_elige_el_menor_decay(cfg):
    c = _elegir([_cand("x", 0.80, decay_bt=6.0, drift=True), _cand("y", 0.70, decay_bt=2.0, drift=True)], cfg)
    assert c["nombre"] == "y"   # P2 §7
