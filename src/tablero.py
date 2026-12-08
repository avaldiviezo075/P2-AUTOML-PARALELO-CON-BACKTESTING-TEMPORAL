"""Tablero de la cartera - Proyecto Final (fase 7).

Enunciado 4.5: "Tablero final de la cartera, generado por el pipeline y organizado
por niveles (resumen, control de ejecucion, performance, negocio y operativo), con
una accion por alerta ... Debe incluir la analitica del tablero". Se genera a
partir de los resultados del monitoreo (historico_mon_lvl_{1,2}.csv, diagnosticos,
gatillos, comparaciones champion/challenger e historial del CD).

Mismo patron que ``scripts/reporte_pages.py`` del repo del profesor: se arma un
JSON con los datos y se inyecta en una plantilla HTML (``reports/plantilla_tablero.html``)
que escribe ``reports/index.html``. El CI publica ``reports/`` en GitHub Pages
(fase 8). Solo agregados: ningun dato por cliente.

Uso manual (dentro del contenedor):  python -m src.tablero
En el pipeline: ultima tarea del DAG de monitoreo y del DAG de aprobacion.
"""

from __future__ import annotations

import glob
import json
import math
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent

# Indicadores principales de cada nivel (variable vacia) que se muestran en el tablero.
# Pregunta que responde cada uno (enunciado 4.5: "que pregunta responde cada indicador").
PREGUNTAS = {
    "psi_score": "¿Cambio la distribucion del score frente a la referencia?",
    "kl_score": "¿Cuanto se separa la distribucion del score (KL) de la referencia?",
    "psi_ponderado_importancia": "¿Cambiaron las variables que mas pesan en el modelo?",
    "pct_variables_psi_ambar_o_rojo": "¿Que porcentaje de variables tiene drift?",
    "psi_grupos_ejecucion": "¿Se desplazaron los clientes entre grupos de ejecucion?",
    "variacion_diagonal_pp": "¿Los clientes cambian de bucket mas que antes?",
    "pct_se_mantiene_bucket": "¿Que porcentaje de clientes se queda en su bucket?",
    "max_variacion_volumen_bucket_pp": "¿Cambio la composicion de la poblacion por bucket?",
    "n_filas": "¿Llego el volumen esperado de clientes?",
    "variacion_volumen_pct": "¿El volumen es parecido al del mes anterior?",
    "fecha_datos_coincide": "¿Los datos son del mes que se esperaba?",
    "duracion_inferencia_s": "¿El DAG de inferencia corre a tiempo?",
    "cpu_pct_max": "¿Hay capacidad de computo suficiente?",
    "ram_pct_max": "¿Hay memoria suficiente?",
    "duplicados_pct": "¿Llegaron filas duplicadas en la entrada?",
    "reintentos_inferencia": "¿Alguna tarea del DAG necesito reintento?",
    "gini_pct": "¿El modelo sigue ordenando bien a los clientes?",
    "gini_caida_pts": "¿Cuanto cayo el Gini frente al backtest?",
    "oe_global": "¿Las probabilidades estan bien calibradas (observado / esperado)?",
    "orden_grupos_pct": "¿El grupo 1 vende mas que el 2, el 2 mas que el 3...?",
    "valor_incremental_por_cliente": "¿Cuanto valor genera el modelo por cliente frente a contactar al azar?",
    "valor_incremental_vs_azar": "¿Cuanto valor total genera el modelo frente al azar?",
    "ganancia_real_top20": "¿Cuanto gano la campana real en el 20 % superior?",
    "negocio_cae_vs_referencia": "¿El valor de negocio cae frente a la referencia?",
}

NIVEL_1 = {
    "control": ["psi_score", "kl_score", "psi_ponderado_importancia", "pct_variables_psi_ambar_o_rojo",
                "psi_grupos_ejecucion", "variacion_diagonal_pp", "pct_se_mantiene_bucket",
                "max_variacion_volumen_bucket_pp", "media_score"],
    "operativo": ["n_filas", "n_filas_mes_anterior", "variacion_volumen_pct", "fecha_datos_coincide",
                  "duracion_inferencia_s", "duracion_mediana_previa_s", "duracion_vs_mediana",
                  "cpu_pct_max", "ram_pct_max", "duplicados_pct", "reintentos_inferencia"],
}
NIVEL_2 = {
    "performance": ["gini_pct", "gini_referencia_pct", "gini_caida_pts", "oe_global", "orden_grupos_pct",
                    "leads_gestionados", "leads_vendidos"],
    "negocio": ["valor_incremental_vs_azar", "valor_incremental_por_cliente", "intentos_top20", "exitos_top20",
                "tasa_top20_pct", "tasa_azar_pct", "ganancia_real_top20",
                "ganancia_esperada_top20", "ratio_real_esperada_top20", "negocio_cae_vs_referencia"],
}
_SEVERIDAD = {"info": -1, "verde": 0, "ambar": 1, "rojo": 2}


# =============================================================================
# Utilidades
# =============================================================================

def _num(mes: str) -> int:
    return int(str(mes).lstrip("p"))


def _limpio(v: Any) -> Any:
    """NaN/inf -> None, para que el JSON sea valido."""
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    return v


def _leer_json(ruta: str) -> Any:
    with open(ruta, "r", encoding="utf-8") as f:
        return json.load(f)


def _peor(estados: List[str]) -> str:
    estados = [e for e in estados if e in _SEVERIDAD and e != "info"]
    return max(estados, key=lambda e: _SEVERIDAD[e]) if estados else "verde"


def _version(modelo: str) -> str:
    """'propension_venta_financiera_v7' -> '7'."""
    return str(modelo).rsplit("_v", 1)[-1]


def _modelo_vigente_por_mes(cfg: Dict[str, Any], meses: List[str], hist: pd.DataFrame) -> Dict[str, str]:
    """Modelo que puntuo cada mes: el de la corrida de inferencia mas reciente del mes.

    Si un mes se reproceso con otro champion (por ejemplo, tras una aprobacion), el
    historico guarda ambas versiones; el tablero muestra la ultima que lo puntuo.
    """
    from src.monitoreo import carpeta_inferencia
    salida = {}
    for mes in meses:
        modelo = None
        carpeta = carpeta_inferencia(cfg, mes)
        if carpeta:
            meta = _leer_json(os.path.join(carpeta, "meta.json"))
            modelo = f"{meta['modelo_registrado']}_v{meta['model_version']}"
        disponibles = hist[hist["fecha"] == mes]["modelo"].unique().tolist()
        if modelo not in disponibles and disponibles:
            modelo = max(disponibles, key=lambda m: int(_version(m)))
        if modelo:
            salida[mes] = modelo
    return salida


def _referencia_monitoreo(cfg: Dict[str, Any], modelo: str, cache: Dict[str, Any]) -> Dict[str, Any]:
    """referencia_monitoreo.json de la version (importancia por permutacion y negocio de referencia).

    Tablero S13 del profesor: "importancia de variables" y "aporte al PSI ponderado". Si la
    referencia no existe (por ejemplo, en las pruebas), devuelve un diccionario vacio.
    """
    v = _version(modelo)
    if v not in cache:
        cache[v] = {}
        try:
            from src.inference import directorio_referencia
            ruta = os.path.join(directorio_referencia(cfg, v), "referencia_monitoreo.json")
            if os.path.exists(ruta):
                cache[v] = _leer_json(ruta)
        except (KeyError, ValueError, OSError):
            pass
    return cache[v]


def _filas_mes(hist: pd.DataFrame, mes: str, modelo: str) -> pd.DataFrame:
    return hist[(hist["fecha"] == mes) & (hist["modelo"] == modelo)]


def _indicadores(df: pd.DataFrame, nombres: List[str]) -> Dict[str, Dict[str, Any]]:
    """Indicadores principales (variable vacia) con valor, estado, accion y pregunta."""
    out = {}
    base = df[df["variable"].fillna("") == ""]
    for ind in nombres:
        s = base[base["indicador"] == ind]
        if not len(s):
            continue
        r = s.iloc[-1]
        out[ind] = {"valor": _limpio(None if pd.isna(r["valor"]) else float(r["valor"])),
                    "estado": r["estado"], "accion": "" if pd.isna(r["accion"]) else r["accion"],
                    "pregunta": PREGUNTAS.get(ind, "")}
    return out


def _por_variable(df: pd.DataFrame, indicador: str, dimension: str | None = None) -> List[Dict[str, Any]]:
    s = df[(df["indicador"] == indicador) & (df["variable"].fillna("") != "")]
    if dimension:
        s = s[s["dimension"] == dimension]
    return [{"variable": r["variable"], "valor": _limpio(None if pd.isna(r["valor"]) else float(r["valor"])),
             "estado": r["estado"], "accion": "" if pd.isna(r["accion"]) else r["accion"]}
            for _, r in s.iterrows()]


# =============================================================================
# Estado del Model Registry (MLflow; si no responde, se deduce del historial)
# =============================================================================

def _estado_registry(cfg: Dict[str, Any], historial: List[Dict[str, Any]]) -> Dict[str, Any]:
    m = cfg.get("mlflow", {})
    alias = {"champion": m.get("alias_champion", "champion"),
             "champion_anterior": m.get("alias_champion_anterior", "champion_anterior"),
             "challenger": m.get("alias_challenger", "challenger")}
    try:
        from mlflow.tracking import MlflowClient
        from src.inference import _configurar_tracking
        _configurar_tracking(cfg)
        cli = MlflowClient()
        estado = {}
        for clave, nombre in alias.items():
            try:
                mv = cli.get_model_version_by_alias(m["modelo_registrado"], nombre)
                estado[clave] = {"version": str(mv.version), "algoritmo": (mv.tags or {}).get("algoritmo")
                                 or (mv.tags or {}).get("model_name")}
            except Exception:
                estado[clave] = None
        estado["fuente"] = "MLflow Model Registry"
        return estado
    except Exception:
        champion = None
        for ev in historial:
            if ev.get("accion") in ("aprobar", "revertir"):
                champion = str(ev.get("version"))
        return {"champion": {"version": champion} if champion else None, "champion_anterior": None,
                "challenger": None, "fuente": "historial del CD (MLflow no disponible)"}


# =============================================================================
# Analitica: problemas de fondo, alertas preventivas y acciones (enunciado 4.5)
# =============================================================================

def _tendencia_creciente(valores: List[float | None], n: int = 3) -> bool:
    v = [x for x in valores[-n:] if x is not None]
    return len(v) == n and all(b > a for a, b in zip(v, v[1:]))


def _analitica(cfg: Dict[str, Any], datos: Dict[str, Any]) -> Dict[str, Any]:
    mon = cfg["monitoreo"]
    meses = datos["meses"]
    ult = meses[-1] if meses else None
    problemas, preventivas, acciones = [], [], []

    # 1) Problemas de fondo: el diagnostico cruzado (drift x performance) de cada mes medido
    for mes in meses:
        d = (datos["diagnosticos"].get(mes) or {}).get("diagnostico")
        if d and d.get("caso") != "sin_drift__estable":
            n2 = datos["diagnosticos"][mes].get("nivel_2") or {}
            problemas.append({
                "mes": n2.get("mes_medido", mes), "titulo": d["diagnostico"], "accion": d["accion"],
                "evidencia": (f"Drift en el score o en las variables importantes: {'si' if d['con_drift'] else 'no'}; "
                              f"performance cae (O/E o Gini en rojo): {'si' if d['performance_cae'] else 'no'}. "
                              f"Gini {n2.get('gini_pct', 0):.1f} %, O/E {n2.get('oe_global', 0):.2f}.")})
    # Cruce variable-target: relacion P(y|X) que cambio en el ultimo mes medido
    if datos["nivel_2"]:
        ult_med = list(datos["nivel_2"].keys())[-1]
        rojas = [v["variable"] for v in datos["nivel_2"][ult_med]["var_target"] if v["estado"] == "rojo"]
        if rojas:
            problemas.append({"mes": ult_med, "titulo": "Cambio en la relacion variable-target",
                              "evidencia": f"Variables importantes con diferencia relativa > {mon['var_target_rel']*100:.0f} % "
                                           f"en un tramo relevante: {', '.join(rojas)}.",
                              "accion": mon["acciones"]["var_target_max_dif_relativa_pct"]["rojo"]})

    # 2) Alertas preventivas: tendencias que suben 3 meses seguidos sin llegar a rojo.
    #    Cada tendencia usa solo los meses de un mismo modelo (no se mezclan champions).
    serie = datos["series_nivel_1"]
    por_modelo: Dict[str, List[str]] = {}
    for m in meses:
        por_modelo.setdefault(datos["vigente"][m], []).append(m)
    for modelo, ms in por_modelo.items():
        for ind, umbral in (("psi_score", mon["psi"]), ("psi_ponderado_importancia", mon["psi"]),
                            ("pct_variables_psi_ambar_o_rojo", None), ("duracion_inferencia_s", None)):
            valores = [serie[m].get(ind, {}).get("valor") for m in ms]
            if _tendencia_creciente(valores) and serie[ms[-1]].get(ind, {}).get("estado") != "rojo":
                preventivas.append({
                    "indicador": ind, "pregunta": PREGUNTAS.get(ind, ""), "modelo": f"v{_version(modelo)}",
                    "detalle": f"Con v{_version(modelo)} sube 3 meses seguidos ({', '.join(ms[-3:])}): "
                               f"{', '.join(f'{v:.3g}' for v in valores[-3:])}"
                               + (f"; rojo desde {umbral[1]}" if umbral else "") + ".",
                    "accion": "Actuar antes de que cruce el umbral rojo: revisar las variables que lo empujan."})
    ult_modelo = datos["vigente"].get(ult)
    if ult_modelo and len(por_modelo.get(ult_modelo, [])) < 3:
        preventivas.append({"indicador": "tendencia", "modelo": f"v{_version(ult_modelo)}",
                            "pregunta": "¿Hay tendencia del champion vigente?",
                            "detalle": f"v{_version(ult_modelo)} lleva {len(por_modelo[ult_modelo])} mes(es) en produccion: "
                                       "su tendencia se puede leer desde su tercer mes.",
                            "accion": "Vigilar los indicadores de nivel 1 cada mes hasta tener tendencia propia."})
    # Calibracion: O/E fuera de la banda verde en meses medidos seguidos
    oe = [(m, v["indicadores"].get("oe_global", {}).get("valor")) for m, v in datos["nivel_2"].items()]
    fuera = [m for m, v in oe if v is not None and not (mon["oe_verde"][0] <= v <= mon["oe_verde"][1])]
    if len(fuera) >= 2:
        preventivas.append({"indicador": "oe_global", "pregunta": PREGUNTAS["oe_global"],
                            "detalle": f"O/E fuera de [{mon['oe_verde'][0]}, {mon['oe_verde'][1]}] en {', '.join(fuera)}.",
                            "accion": mon["acciones"]["oe_global"]["rojo"]})
    # Variables en ambar en el ultimo mes (aun no rojas): candidatas a vigilar
    if ult:
        ambar = [v["variable"] for v in datos["drift_variables"].get(ult, []) if v["estado"] == "ambar"]
        if ambar:
            preventivas.append({"indicador": "psi", "pregunta": "¿Que variables se acercan al umbral rojo?",
                                "detalle": f"PSI en ambar en {ult}: {', '.join(ambar[:8])}.",
                                "accion": mon["acciones"]["psi"]["ambar"]})

    # 3) Acciones preventivas y prescriptivas: estado del CD/CT y runbook del ultimo mes
    reg = datos["registry"]
    pend = datos["challenger_pendiente"]
    ganadores = [c for c in datos["comparaciones"] if c["resultado"] == "gana" and c.get("tipo") != "demostracion"]
    if ganadores and reg.get("champion") and str(reg["champion"]["version"]) == str(ganadores[-1]["version"]):
        g = ganadores[-1]
        acciones.append({"tipo": "resuelto", "texto": (
            f"El gatillo de {g['origen_gatillo']} entreno el challenger v{g['version']} ({g['algoritmo']}), que gano la politica "
            f"en {g['mes_comparacion']} (Gini {g['champion']['gini_pct']:.1f} -> {g['challenger']['gini_pct']:.1f}, "
            f"O/E {g['challenger']['oe_global']:.2f}) y fue aprobado por la persona responsable: es el champion actual.")})
    if pend:
        acciones.append({"tipo": "prescriptiva", "texto": f"Hay un challenger esperando aprobacion: revisar la comparacion "
                         f"y aprobar o rechazar con el DAG aprobacion_challenger (modo {mon['challenger']['modo_aprobacion']})."})
    if reg.get("champion"):
        acciones.append({"tipo": "preventiva", "texto": f"Champion vigente: v{reg['champion']['version']}. "
                         "Vigilar sus primeros meses medidos: el gatillo solo cuenta los meses que puntuo este champion."})
    # Runbook agrupado por indicador (una accion por tipo de alerta, con sus variables)
    grupos: Dict[tuple, List[str]] = {}
    for a in datos["alertas"]:
        if a["estado"] == "rojo" and a["accion"]:
            grupos.setdefault((a["indicador"], a["accion"]), []).append(a["variable"])
    for (ind, acc), vars_ in sorted(grupos.items(), key=lambda kv: -len(kv[1])):
        vs = [v for v in vars_ if v]
        detalle = f" en {len(vs)} caso(s): {', '.join(vs[:5])}{'...' if len(vs) > 5 else ''}" if vs else ""
        acciones.append({"tipo": "runbook", "texto": f"{ind} en rojo{detalle}. {acc}"})
    return {"problemas": problemas, "preventivas": preventivas, "acciones": acciones[:12]}


# =============================================================================
# Construccion de los datos del tablero
# =============================================================================

def construir_datos(cfg: Dict[str, Any]) -> Dict[str, Any]:
    from src.monitoreo import directorio_monitoreo, leer_historico, ruta_pendiente

    mon = cfg["monitoreo"]
    tcfg = cfg.get("tablero", {})
    h1, h2 = leer_historico(cfg, 1), leer_historico(cfg, 2)
    if h1 is None:
        raise FileNotFoundError("No hay historico de monitoreo: corre primero monitoreo_venta_financiera.")
    meses = sorted(h1["fecha"].unique().tolist(), key=_num)
    vigente = _modelo_vigente_por_mes(cfg, meses, h1)

    series_1, drift_vars, volumen, grupos = {}, {}, {}, {}
    refs: Dict[str, Any] = {}
    for mes in meses:
        f = _filas_mes(h1, mes, vigente[mes])
        series_1[mes] = _indicadores(f, NIVEL_1["control"] + NIVEL_1["operativo"])
        vars_ = sorted(_por_variable(f, "psi", "datos_preprocesado"), key=lambda r: -(r["valor"] or 0))
        # Importancia por permutacion del modelo que puntuo el mes y aporte al PSI ponderado
        # (PSI ponderado = suma de importancia x PSI; las importancias suman 1)
        refm = _referencia_monitoreo(cfg, vigente[mes], refs)
        imp = refm.get("importancia", {})
        shap = refm.get("importancia_shap") or {}
        for r in vars_:
            w = imp.get(r["variable"])
            r["importancia"] = _limpio(w)
            r["shap"] = _limpio(shap.get(r["variable"]))
            r["aporte"] = _limpio(w * r["valor"]) if w is not None and r["valor"] is not None else None
        drift_vars[mes] = vars_
        volumen[mes] = _por_variable(f, "volumen_bucket_pct")
        grupos[mes] = _por_variable(f, "pct_clientes_grupo")

    # Evolucion del PSI de las 6 variables con mas drift en el ultimo mes
    top_vars = [v["variable"] for v in drift_vars[meses[-1]][:6]]
    evol_vars = {v: [next((r["valor"] for r in drift_vars[m] if r["variable"] == v), None) for m in meses]
                 for v in top_vars}

    nivel_2 = {}
    if h2 is not None and len(h2):
        meses2 = sorted(h2["fecha"].unique().tolist(), key=_num)
        vig2 = _modelo_vigente_por_mes(cfg, meses2, h2)
        for mes in meses2:
            f = _filas_mes(h2, mes, vig2[mes])
            nivel_2[mes] = {"modelo": vig2[mes],
                            "indicadores": _indicadores(f, NIVEL_2["performance"] + NIVEL_2["negocio"]),
                            "oe_decil": _por_variable(f, "oe_decil"),
                            "tasa_grupo": _por_variable(f, "tasa_venta_grupo_pct"),
                            "leads_gestionados_grupo": _por_variable(f, "leads_gestionados_grupo"),
                            "leads_vendidos_grupo": _por_variable(f, "leads_vendidos_grupo"),
                            "ref_leads": _referencia_monitoreo(cfg, vig2[mes], refs).get("leads", {}),
                            "var_target": _por_variable(f, "var_target_max_dif_relativa_pct"),
                            "ref_negocio": _referencia_monitoreo(cfg, vig2[mes], refs).get("negocio", {})}

    base = directorio_monitoreo(cfg)
    diagnosticos = {m: _leer_json(p) for m in meses
                    for p in [os.path.join(base, m, f"diagnostico_{m}.json")] if os.path.exists(p)}
    gatillos = {m: _leer_json(p) for m in meses
                for p in [os.path.join(base, m, f"gatillo_{m}.json")] if os.path.exists(p)}

    comparaciones = []
    for ruta in sorted(glob.glob(os.path.join(base, "challenger", "comparacion_v*.json")),
                       key=lambda p: int(Path(p).stem.split("_v")[-1])):
        c = _leer_json(ruta)
        # tipo: "gatillo" (lo disparo la politica), "forzado" (gatillo forzado y declarado,
        # enunciado 4.1, con la politica real) o "demostracion" (politica distinta a la de config)
        tipo = ("gatillo" if not c.get("demostracion") else
                "forzado" if c.get("politica", {}).get("aceptacion") == mon["challenger"]["aceptacion"]
                else "demostracion")
        comparaciones.append({"tipo": tipo,
            "version": c["challenger"]["version"], "algoritmo": c["challenger"]["algoritmo"],
            "origen_gatillo": c.get("origen_gatillo"), "mes_comparacion": c.get("mes_comparacion"),
            "demostracion": c.get("demostracion"), "resultado": c.get("resultado"), "motivo": c.get("motivo"),
            "champion": {k: c["champion"].get(k) for k in ("version", "algoritmo", "gini_pct", "oe_global", "ganancia_real_top")},
            "challenger": {k: c["challenger"].get(k) for k in ("gini_pct", "oe_global", "ganancia_real_top",
                                                                  "periodos_entrenamiento", "periodo_referencia")},
            "criterios": {k: {"cumple": v.get("cumple"), "regla": v.get("regla")} for k, v in c.get("criterios", {}).items()},
            "fecha": c.get("fecha")})

    # Historial del CD: el nombre del responsable solo se publica si config.yaml lo indica
    ruta_hist = os.path.join(base, "challenger", "historial_champion.json")
    historial = _leer_json(ruta_hist) if os.path.exists(ruta_hist) else []
    publico = tcfg.get("responsable_publico", "Responsable del modelo")
    # "superado": la demostracion antigua que aprobo contra la politica (fase 6, corregida)
    # y la reversion que la deshizo. Se conservan por trazabilidad, marcadas.
    contra = set()
    historial_pub = []
    for e in historial:
        superado = e.get("decision") == "aprobado_contra_politica"
        if superado:
            contra.add(str(e.get("version")))
        if e.get("accion") == "revertir" and str(e.get("champion_saliente")) in contra:
            superado = True
        historial_pub.append({
            "fecha": e.get("fecha"), "accion": e.get("accion"), "version": str(e.get("version")),
            "champion_saliente": e.get("champion_saliente"), "decision": e.get("decision"),
            "resultado_politica": e.get("resultado_politica"), "motivo": e.get("motivo"),
            "responsable": e.get("responsable") if tcfg.get("mostrar_nombre_responsable") else publico,
            "superado": superado})

    pendiente = _leer_json(ruta_pendiente(cfg)) if os.path.exists(ruta_pendiente(cfg)) else None

    # Alertas del ultimo mes (nivel 1) y del ultimo mes medido (nivel 2): una accion por alerta
    alertas = []
    ult = meses[-1]
    for _, r in _filas_mes(h1, ult, vigente[ult]).iterrows():
        if r["estado"] in ("ambar", "rojo"):
            alertas.append({"nivel": 1, "mes": ult, "dimension": r["dimension"], "indicador": r["indicador"],
                            "variable": "" if pd.isna(r["variable"]) else r["variable"],
                            "valor": _limpio(None if pd.isna(r["valor"]) else float(r["valor"])),
                            "estado": r["estado"], "accion": "" if pd.isna(r["accion"]) else r["accion"]})
    if nivel_2:
        ult2 = list(nivel_2.keys())[-1]
        for _, r in _filas_mes(h2, ult2, nivel_2[ult2]["modelo"]).iterrows():
            if r["estado"] in ("ambar", "rojo"):
                alertas.append({"nivel": 2, "mes": ult2, "dimension": r["dimension"], "indicador": r["indicador"],
                                "variable": "" if pd.isna(r["variable"]) else r["variable"],
                                "valor": _limpio(None if pd.isna(r["valor"]) else float(r["valor"])),
                                "estado": r["estado"], "accion": "" if pd.isna(r["accion"]) else r["accion"]})
    alertas.sort(key=lambda a: (-_SEVERIDAD[a["estado"]], a["nivel"], a["dimension"]))

    # Semaforo por nivel (ultimo mes): resumen de la cartera
    d_ult = diagnosticos.get(ult, {})
    n1 = d_ult.get("nivel_1", {})
    ult2 = list(nivel_2.keys())[-1] if nivel_2 else None
    semaforo = {
        "control": {"estado": _peor([n1.get(k) for k in ("datos", "score", "migracion", "grupos")]), "mes": ult},
        "operativo": {"estado": n1.get("operativo", "verde"), "mes": ult},
        "performance": {"estado": _peor([i["estado"] for k, i in nivel_2[ult2]["indicadores"].items()
                                         if k in NIVEL_2["performance"]]) if ult2 else "info", "mes": ult2},
        "negocio": {"estado": _peor([i["estado"] for k, i in nivel_2[ult2]["indicadores"].items()
                                     if k in NIVEL_2["negocio"]]) if ult2 else "info", "mes": ult2},
    }

    datos = {
        "generado": datetime.now().strftime("%d/%m/%Y %H:%M"),
        "modelo_registrado": cfg["mlflow"]["modelo_registrado"],
        "meses": meses, "vigente": vigente, "rezago": mon["rezago_target_meses"],
        "umbrales": {"psi": mon["psi"], "migracion_pp": mon["migracion_pp"], "gini_caida_pts": mon["gini_caida_pts"],
                     "gini_banda": mon["gini_banda"], "oe_verde": mon["oe_verde"], "oe_ambar": mon["oe_ambar"],
                     "orden_grupos_pct": mon["orden_grupos_pct"], "negocio_top": mon["negocio_top"],
                     "tecnologicos": cfg.get("monitoreo_drift", {}).get("umbrales_tecnologicos", {})},
        "politicas": {"gatillo": mon["gatillo"], "aceptacion": mon["challenger"]["aceptacion"],
                      "ventana_meses": mon["challenger"]["ventana_meses"],
                      "modo_aprobacion": mon["challenger"]["modo_aprobacion"]},
        "series_nivel_1": series_1, "drift_variables": drift_vars, "evol_variables": evol_vars,
        "volumen_bucket": volumen, "grupos": grupos, "nivel_2": nivel_2,
        "diagnosticos": diagnosticos, "gatillos": gatillos, "comparaciones": comparaciones,
        "historial_cd": historial_pub, "challenger_pendiente": pendiente, "alertas": alertas,
        "semaforo": semaforo,
        "negocio_params": {k: cfg.get("metrica_negocio", {}).get(k) for k in ("valor_cliente", "costo_contacto")},
        "airflow_url": tcfg.get("airflow_url", "http://localhost:8080"),
        "dag_aprobacion": "aprobacion_challenger",
    }
    datos["registry"] = _estado_registry(cfg, historial)
    datos["analitica"] = _analitica(cfg, datos)
    return datos


def generar_tablero(cfg: Dict[str, Any] | None = None) -> str:
    """Escribe reports/index.html a partir de la plantilla y los datos del monitoreo."""
    if cfg is None:
        from src.inference import cargar_config
        cfg = cargar_config()
    tcfg = cfg.get("tablero", {})
    salida = RAIZ / tcfg.get("output_dir", "reports")
    plantilla = salida / tcfg.get("plantilla", "plantilla_tablero.html")
    datos = construir_datos(cfg)
    texto = json.dumps(datos, ensure_ascii=False, default=str).replace("</", "<\\/")
    html = plantilla.read_text(encoding="utf-8").replace("__DATOS__", texto)
    ruta = salida / "index.html"
    ruta.write_text(html, encoding="utf-8")
    print(f"[Tablero] {ruta} | meses {datos['meses'][0]}-{datos['meses'][-1]} | "
          f"{len(datos['alertas'])} alertas | champion v{(datos['registry'].get('champion') or {}).get('version')}")
    return str(ruta)


if __name__ == "__main__":
    generar_tablero()
