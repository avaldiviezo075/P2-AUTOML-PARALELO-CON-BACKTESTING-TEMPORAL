"""config.yaml coherente: las politicas se cambian sin tocar codigo (enunciado 4.1)."""


def test_umbrales_en_orden_ambar_menor_que_rojo(cfg):
    m = cfg["monitoreo"]
    for clave in ("psi", "migracion_pp", "nulos_pp", "gini_caida_pts", "gini_banda"):
        ambar, rojo = m[clave]
        assert ambar < rojo, clave
    # orden de grupos: ambar bajo 93 %, rojo bajo 80 % (umbral decreciente)
    assert m["orden_grupos_pct"][0] > m["orden_grupos_pct"][1]
    assert m["oe_ambar"][0] <= m["oe_verde"][0] < 1 < m["oe_verde"][1] <= m["oe_ambar"][1]


def test_umbrales_psi_del_enunciado(cfg):
    # Enunciado 4.3 y tablero S13: 10 % ambar, 25 % rojo
    assert cfg["monitoreo"]["psi"] == [0.10, 0.25]


def test_politica_de_gatillo_declarada(cfg):
    g = cfg["monitoreo"]["gatillo"]
    casos = cfg["monitoreo"]["diagnostico"]["casos"]
    assert set(g["casos"]) <= set(casos)
    assert g["meses_confirmacion"] >= 1
    assert g["gini_caida_inmediata_pts"] > 0


def test_politica_de_aceptacion_y_modo_de_aprobacion(cfg):
    ch = cfg["monitoreo"]["challenger"]
    assert ch["modo_aprobacion"] in ("manual", "automatico")
    assert ch["aceptacion"]["gini_margen_pts"] >= 0
    assert ch["ventana_meses"] >= 1


def test_aliases_del_registry(cfg):
    m = cfg["mlflow"]
    assert m["alias_champion"] == "champion"
    assert m["alias_challenger"] == "challenger"
    assert m["alias_champion_anterior"] not in (m["alias_champion"], m["alias_challenger"])


def test_cada_indicador_con_umbral_tiene_accion(cfg):
    acciones = cfg["monitoreo"]["acciones"]
    for ind in ("psi_score", "psi_ponderado_importancia", "gini_caida_pts", "oe_global", "orden_grupos_pct"):
        assert acciones[ind].get("rojo"), ind


def test_tablero_no_publica_el_nombre_por_defecto(cfg):
    assert cfg["tablero"]["mostrar_nombre_responsable"] is False
