"""CD: aprobar, rechazar y revertir con un Model Registry simulado (sin MLflow).

Enunciado 4.4: "quien aprueba el reemplazo y en que punto, y como se revierte".
PDF S14: el challenger "solo lo reemplaza si la supera".
"""
from types import SimpleNamespace

import pytest

import src.challenger as ch


class RegistroFalso:
    """Lo minimo de MlflowClient que usan aprobar/rechazar/revertir."""

    def __init__(self, tags_por_version, aliases):
        self.tags = {v: dict(t) for v, t in tags_por_version.items()}
        self.aliases = dict(aliases)

    def get_model_version(self, nombre, version):
        return SimpleNamespace(version=version, tags=self.tags[str(version)])

    def get_model_version_by_alias(self, nombre, alias):
        if alias not in self.aliases:
            raise KeyError(alias)
        return SimpleNamespace(version=self.aliases[alias])

    def set_registered_model_alias(self, nombre, alias, version):
        self.aliases[alias] = str(version)

    def delete_registered_model_alias(self, nombre, alias):
        self.aliases.pop(alias, None)

    def set_model_version_tag(self, nombre, version, clave, valor):
        self.tags[str(version)][clave] = valor


@pytest.fixture
def registro(monkeypatch, tmp_path):
    reg = RegistroFalso({"1": {}, "6": {"comparacion": "pierde"}, "7": {"comparacion": "gana"}, "8": {}},
                        {"champion": "1", "challenger": "7"})
    eventos = []
    monkeypatch.setattr(ch, "_registry", lambda cfg: (reg, "modelo", "champion", "challenger", "champion_anterior"))
    monkeypatch.setattr(ch, "registrar_evento", lambda cfg, ev: eventos.append(ev) or ev)
    monkeypatch.setattr(ch, "ruta_pendiente", lambda cfg: str(tmp_path / "challenger_pendiente.json"))
    reg.eventos = eventos
    return reg


def test_aprobar_un_challenger_que_gano(cfg, registro):
    ev = ch.aprobar(cfg, "7", "Responsable del modelo", "gana la politica")
    assert registro.aliases["champion"] == "7"
    assert registro.aliases["champion_anterior"] == "1"
    assert "challenger" not in registro.aliases
    assert registro.tags["7"]["decision"] == "aprobado" and ev["champion_saliente"] == "1"


def test_no_se_aprueba_un_challenger_que_perdio(cfg, registro):
    with pytest.raises(ValueError, match="no supero la politica"):
        ch.aprobar(cfg, "6", "Responsable del modelo")
    assert registro.aliases["champion"] == "1"


def test_no_se_aprueba_sin_comparacion(cfg, registro):
    with pytest.raises(ValueError, match="no paso por la comparacion"):
        ch.aprobar(cfg, "8", "Responsable del modelo")


def test_revertir_vuelve_al_champion_anterior_en_un_paso(cfg, registro):
    ch.aprobar(cfg, "7", "Responsable del modelo")
    ev = ch.revertir(cfg, "Responsable del modelo", "simulacro")
    assert registro.aliases["champion"] == "1"
    assert "champion_anterior" not in registro.aliases
    assert registro.tags["7"]["decision"] == "revertido" and ev["champion_saliente"] == "7"


def test_reaprobar_despues_de_revertir(cfg, registro):
    ch.aprobar(cfg, "7", "Responsable del modelo")
    ch.revertir(cfg, "Responsable del modelo")
    ch.aprobar(cfg, "7", "Responsable del modelo")   # sigue con comparacion = gana
    assert registro.aliases["champion"] == "7" and registro.aliases["champion_anterior"] == "1"


def test_revertir_sin_champion_anterior_falla(cfg, registro):
    with pytest.raises(ValueError, match="no hay a que version revertir"):
        ch.revertir(cfg, "Responsable del modelo")


def test_rechazar_quita_el_challenger(cfg, registro):
    ch.rechazar(cfg, "7", "Responsable del modelo", "no convence")
    assert "challenger" not in registro.aliases and registro.aliases["champion"] == "1"
    assert registro.tags["7"]["decision"] == "rechazado_por_responsable"
