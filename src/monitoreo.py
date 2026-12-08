"""Monitoreo de data drift y concept drift - Proyecto Final (fase 3).

Indicadores de la Seccion 4.3 del enunciado y del tablero de la S13, con la
salida del contrato de la clase 13: ``mon_lvl_1_<mes>.csv`` (al ejecutar el
mes: datos, score, grupos y operativo) y ``mon_lvl_2_<mes>.csv`` (cuando el
target madura: performance y negocio). Cada fila es un indicador:

    modelo, fecha, nivel, dimension, variable, indicador, valor, estado, accion, medido_en

``estado`` es verde / ambar / rojo (o ``info`` si el indicador no tiene umbral).
Todos los umbrales y acciones vienen de ``config.yaml`` (bloque ``monitoreo``).
Las funciones de PSI, KL, deciles y matriz de transicion son las de la P3
(src/drift.py).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.drift import (
    asignar_deciles,
    asignar_grupos_referencia,
    calcular_cortes,
    distribucion_categorica,
    distribucion_por_cortes,
    kl,
    porcentaje_nulos,
    proporciones_enteros,
    psi,
    psi_categorica,
)

COLUMNAS = ["modelo", "fecha", "nivel", "dimension", "variable", "indicador",
            "valor", "estado", "accion", "medido_en"]
_SEVERIDAD = {"info": -1, "verde": 0, "ambar": 1, "rojo": 2}


# =============================================================================
# Utilidades
# =============================================================================

def numero_mes(mes: str) -> int:
    """``"p7"`` -> 7."""
    return int(str(mes).lstrip("p"))


def semaforo(valor: float, ambar: float, rojo: float) -> str:
    """verde si valor < ambar, ambar si ambar <= valor < rojo, rojo si valor >= rojo."""
    if valor is None or (isinstance(valor, float) and np.isnan(valor)):
        return "info"
    if valor >= rojo:
        return "rojo"
    if valor >= ambar:
        return "ambar"
    return "verde"


def peor_estado(estados) -> str:
    estados = [e for e in estados if e]
    return max(estados, key=lambda e: _SEVERIDAD.get(e, 0)) if estados else "verde"


def _fila(ctx: Dict[str, Any], nivel: int, dimension: str, indicador: str, valor: Any,
          estado: str = "info", variable: str = "", fecha: str | None = None) -> Dict[str, Any]:
    acciones = ctx["cfg"]["monitoreo"]["acciones"]
    accion = acciones.get(indicador, acciones.get(dimension, {})) if isinstance(acciones, dict) else {}
    texto = accion.get(estado, "") if isinstance(accion, dict) else ""
    return {"modelo": ctx["modelo"], "fecha": fecha or ctx["mes"], "nivel": nivel,
            "dimension": dimension, "variable": variable, "indicador": indicador,
            "valor": None if valor is None else (round(float(valor), 6) if isinstance(valor, (int, float, np.floating, np.integer)) else valor),
            "estado": estado, "accion": texto, "medido_en": ctx["mes"]}


def carpeta_inferencia(cfg: Dict[str, Any], mes: str) -> str | None:
    """Carpeta de la corrida de inferencia mas reciente del mes (con meta.json)."""
    base = Path(cfg["inference"]["output_dir"], mes)
    if not base.exists():
        return None
    cands = sorted((p for p in base.iterdir() if (p / "meta.json").exists()),
                   key=lambda p: (p / "meta.json").stat().st_mtime, reverse=True)
    return str(cands[0]) if cands else None


def directorio_monitoreo(cfg: Dict[str, Any], mes: str | None = None) -> str:
    base = cfg["monitoreo"]["output_dir"]
    if not os.path.isabs(base):
        base = os.path.join(str(Path(__file__).resolve().parent.parent), base)
    return os.path.join(base, mes) if mes else base


# =============================================================================
# Referencia adicional del monitoreo (una vez por version del champion)
# =============================================================================

def importancia_shap(modelo: Any, X: pd.DataFrame) -> Dict[str, float] | None:
    """Importancia SHAP nativa de los boosting (feedback del avance, 2026-12-05).

    XGBoost (``pred_contribs``), LightGBM (``pred_contrib``) y CatBoost
    (``ShapValues``) calculan los valores SHAP exactos de sus arboles sin
    librerias nuevas. Importancia = promedio de |SHAP| por variable (sin la
    columna del sesgo), normalizada a suma 1. Para otros algoritmos devuelve
    None y el tablero usa solo la importancia por permutacion.
    """
    nombre = type(modelo).__name__
    try:
        if nombre == "XGBClassifier":
            import xgboost as xgb
            contrib = modelo.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
        elif nombre == "LGBMClassifier":
            contrib = modelo.predict(X, pred_contrib=True)
        elif nombre == "CatBoostClassifier":
            from catboost import Pool
            contrib = modelo.get_feature_importance(Pool(X), type="ShapValues")
        else:
            return None
    except Exception as e:  # pragma: no cover - depende de la libreria instalada
        print(f"[Monitoreo] SHAP no disponible para {nombre}: {e}")
        return None
    valores = np.abs(np.asarray(contrib)[:, : X.shape[1]]).mean(axis=0)
    total = valores.sum()
    pesos = valores / total if total > 0 else np.full(len(valores), 1 / len(valores))
    return {c: round(float(w), 6) for c, w in sorted(zip(X.columns, pesos), key=lambda t: -t[1])}


def construir_referencia_monitoreo(cfg: Dict[str, Any], campeon: Dict[str, Any], ref_dir: str,
                                   resumen_ref: Dict[str, Any]) -> Dict[str, Any]:
    """Importancia de variables, tramos variable-target y valor de negocio en p6.

    * Importancia: permutacion sobre una muestra de p6 (AUC), valida para
      cualquier algoritmo del AutoML (tablero S13: "Importancia de variables:
      peso de cada variable en el modelo"); se usa para el PSI ponderado y para
      elegir las 5 variables de la relacion variable-target.
    * Importancia SHAP (solo XGBoost, LightGBM y CatBoost): se guarda y se
      muestra al lado de la permutacion como contraste (feedback del avance).
    * Tramos variable-target: cortes de cada variable top sobre p6 y tasa del
      target por tramo (base del indicador P(y | X)).
    * Valor de negocio de referencia: ganancia real y esperada del 20 % superior.

    Se guarda en ``ref_dir/referencia_monitoreo.json`` (idempotente).
    """
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import roc_auc_score
    from src.drive import asegurar_mes
    from src.inference import generar_scores, preprocesar_mes
    from src.posprocessing import posprocesar

    ruta = os.path.join(ref_dir, "referencia_monitoreo.json")
    objetivo = cfg.get("columna_objetivo", "target")
    # Mes de referencia de ESTA version (p6 para v1; un challenger promovido trae el suyo)
    ruta_ref = asegurar_mes(cfg, numero_mes(resumen_ref["meses_referencia"][0]))
    if os.path.exists(ruta):
        with open(ruta, "r", encoding="utf-8") as f:
            salida = json.load(f)
        if "leads" not in salida:
            # Referencia creada antes de agregar los leads por grupo: se completa solo esa parte
            raw = pd.read_csv(ruta_ref)
            y = raw[objetivo].astype(int).to_numpy()
            prob = generar_scores(campeon["modelo"], preprocesar_mes(cfg, raw.drop(columns=[objetivo]),
                                                                    campeon["preprocesador"]))
            salida["leads"] = leads_por_grupo(posprocesar(raw, prob, cfg)["grupo_ejec_tlv"], y)
            with open(ruta, "w", encoding="utf-8") as f:
                json.dump(salida, f, indent=2)
        return salida

    mcfg = cfg["monitoreo"]
    prep = campeon["preprocesador"]
    raw = pd.read_csv(ruta_ref)
    y = raw[objetivo].astype(int).to_numpy()
    X = preprocesar_mes(cfg, raw.drop(columns=[objetivo]), prep)
    modelo = campeon["modelo"]

    # Importancia por permutacion (muestra estratificada de p6)
    n = min(int(mcfg.get("importancia_muestra", 20000)), len(X))
    rng = np.random.RandomState(cfg.get("random_seed", 42))
    idx = rng.choice(len(X), size=n, replace=False)

    def _auc(est, Xs, ys):
        p = generar_scores(est, Xs)
        return roc_auc_score(ys, p)

    imp = permutation_importance(modelo, X.iloc[idx], y[idx], scoring=_auc, n_repeats=3,
                                 random_state=cfg.get("random_seed", 42), n_jobs=1)
    pesos = np.clip(imp.importances_mean, 0, None)
    pesos = pesos / pesos.sum() if pesos.sum() > 0 else np.full(len(pesos), 1 / len(pesos))
    importancia = {c: round(float(w), 6) for c, w in sorted(zip(X.columns, pesos), key=lambda t: -t[1])}
    # SHAP nativo (solo boosting), sobre la misma muestra; se muestra junto a la permutacion
    shap = importancia_shap(modelo, X.iloc[idx])

    # Tramos variable-target de las top k variables (sobre la variable como entra al modelo)
    k = int(mcfg.get("var_target_top", 5))
    n_tramos = int(mcfg.get("var_target_tramos", 5))
    tramos = {}
    for col in list(importancia)[:k]:
        cortes = calcular_cortes(X[col], n_tramos)
        t = asignar_deciles(X[col], cortes)
        df_t = pd.DataFrame({"t": t, "y": y}).groupby("t")["y"].agg(["mean", "size"])
        tramos[col] = {"cortes": cortes,
                       "tasa": {str(i): float(r["mean"]) for i, r in df_t.iterrows()},
                       "pct": {str(i): float(r["size"] / len(y)) for i, r in df_t.iterrows()}}

    # Valor de negocio en p6
    prob = generar_scores(modelo, X)
    # Puntuacion y grupo de ejecucion con la misma regla que la inferencia (P3)
    post_ref = posprocesar(raw, prob, cfg)
    negocio = valor_negocio(cfg, prob, post_ref["puntuacion_tlv"].to_numpy(), y)

    salida = {"importancia": importancia, "importancia_shap": shap, "tramos_var_target": tramos, "negocio": negocio,
              "leads": leads_por_grupo(post_ref["grupo_ejec_tlv"], y), "modelo_version": campeon["version"]}
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(salida, f, indent=2)
    return salida


def valor_negocio(cfg: Dict[str, Any], prob: np.ndarray, puntuacion: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    """Ganancia real y esperada del 20 % superior y valor incremental frente al azar.

    Enunciado 4.3: "Ganancia real capturada por el 20 % superior frente a la
    esperada, y valor incremental frente a contactar al azar". Usa
    ``metrica_negocio`` (valor_cliente, costo_contacto) del parcial.
    """
    mn = cfg.get("metrica_negocio", {})
    v, c = float(mn.get("valor_cliente", 500.0)), float(mn.get("costo_contacto", 50.0))
    top = float(cfg["monitoreo"].get("negocio_top", 0.20))
    n_top = max(int(round(len(y) * top)), 1)
    orden = np.argsort(-np.asarray(puntuacion))[:n_top]
    ventas = float(np.sum(y[orden]))
    real = ventas * v - n_top * c
    esperada = float(np.sum(prob[orden])) * v - n_top * c
    azar = float(np.mean(y)) * n_top * v - n_top * c
    # real - azar = intentos x (tasa con modelo - tasa al azar) x valor unitario (tablero S13);
    # sin grupo de control en el dataset, la tasa al azar es la tasa de venta de todo el mes
    return {"n_top": n_top, "ventas_top": int(ventas), "tasa_top_pct": round(ventas / n_top * 100, 4),
            "tasa_azar_pct": round(float(np.mean(y)) * 100, 4),
            "ganancia_real": round(real, 2), "ganancia_esperada": round(esperada, 2),
            "ratio_real_esperada": round(real / esperada, 4) if esperada else None,
            "valor_incremental": round(real - azar, 2),
            "valor_incremental_por_cliente": round((real - azar) / len(y), 4)}


def leads_por_grupo(grupos: Any, y: np.ndarray) -> Dict[str, List[int]]:
    """Leads gestionados y vendidos por grupo de ejecucion (tablero S13, Performance III).

    Gestionados = clientes del grupo con target medido; vendidos = los que compraron.
    """
    t = pd.DataFrame({"g": np.asarray(grupos).astype(int), "y": np.asarray(y).astype(int)})
    t = t.groupby("g")["y"].agg(["size", "sum"]).sort_index()
    return {"grupos": [int(g) for g in t.index], "gestionados": [int(v) for v in t["size"]],
            "vendidos": [int(v) for v in t["sum"]]}


# =============================================================================
# Nivel 1 — al ejecutar el mes (sin target)
# =============================================================================

def drift_variables(ctx: Dict[str, Any], df_crudo: pd.DataFrame, X: pd.DataFrame) -> List[Dict[str, Any]]:
    """PSI/KL por variable (crudo y preprocesado), % de nulos y PSI ponderado por importancia."""
    cfg, ref, refm = ctx["cfg"], ctx["ref"], ctx["refm"]
    m = cfg["monitoreo"]
    eps = float(cfg["monitoreo_drift"].get("epsilon", 1e-6))
    otros = cfg["monitoreo_drift"].get("categoria_otros", "Otros")
    a, r = m["psi"]
    categoricas = set(ref["categoricas"])
    filas, psis = [], {}
    for col in ref["features"]:
        for etapa, perfil, serie in (("crudo", ref["crudo"][col], df_crudo[col]),
                                     ("preprocesado", ref["preprocesado"][col], X[col])):
            # Mismo tratamiento que la referencia (P3): los nulos se excluyen del histograma
            if col in categoricas:
                cats = [c for c in perfil["categorias"] if c != otros]
                act = distribucion_categorica(serie, cats, otros)
                v = psi_categorica(perfil["dist"], act, eps)
            else:
                act = distribucion_por_cortes(serie, perfil["cortes"])
                v = psi(perfil["dist"], act, eps)
            filas.append(_fila(ctx, 1, f"datos_{etapa}", "psi", v, semaforo(v, a, r), col))
            if etapa == "preprocesado":
                psis[col] = v
        nul = porcentaje_nulos(df_crudo[col])
        filas.append(_fila(ctx, 1, "datos_crudo", "pct_nulos_variacion_pp",
                           nul - ref["crudo"][col]["pct_nulos"],
                           semaforo(abs(nul - ref["crudo"][col]["pct_nulos"]), *m["nulos_pp"]), col))
    pesos = refm["importancia"]
    ponderado = float(sum(pesos.get(c, 0.0) * v for c, v in psis.items()))
    filas.append(_fila(ctx, 1, "datos_preprocesado", "psi_ponderado_importancia", ponderado,
                       semaforo(ponderado, a, r)))
    n_alerta = sum(1 for v in psis.values() if v >= a)
    filas.append(_fila(ctx, 1, "datos_preprocesado", "pct_variables_psi_ambar_o_rojo",
                       n_alerta / len(psis) * 100 if psis else 0.0))
    return filas


def drift_score(ctx: Dict[str, Any], post: pd.DataFrame, previo: Dict[str, Any] | None) -> List[Dict[str, Any]]:
    """PSI/KL del score, volumen por bucket y migraciones frente al mes anterior."""
    cfg, ref = ctx["cfg"], ctx["ref"]
    m = cfg["monitoreo"]
    eps = float(cfg["monitoreo_drift"].get("epsilon", 1e-6))
    col_id = cfg["inference"]["columna_id"]
    cortes = ref["score"]["cortes"]
    prob = post["prob"].to_numpy()
    dist = distribucion_por_cortes(prob, cortes)
    v_psi, v_kl = psi(ref["score"]["dist"], dist, eps), kl(ref["score"]["dist"], dist, eps)
    filas = [_fila(ctx, 1, "score", "psi_score", v_psi, semaforo(v_psi, *m["psi"])),
             _fila(ctx, 1, "score", "kl_score", v_kl),
             _fila(ctx, 1, "score", "media_score", float(prob.mean()))]

    # Volumen por bucket frente al mes anterior (pp)
    dist_prev = previo["dist"] if previo else ref["score"]["dist"]
    var_bucket = [(x - y) * 100 for x, y in zip(dist, dist_prev)]
    peor = max(var_bucket, key=abs)
    filas.append(_fila(ctx, 1, "migracion", "max_variacion_volumen_bucket_pp", peor,
                       semaforo(abs(peor), *m["migracion_pp"])))
    for i, (x, dv) in enumerate(zip(dist, var_bucket), start=1):
        filas.append(_fila(ctx, 1, "migracion", "volumen_bucket_pct", x * 100, "info", f"bucket_{i}"))

    # Matriz de migracion (enunciado 4.3): crosstab normalizado por fila, diagonal = se mantiene
    if previo is not None and previo.get("scores") is not None:
        ant = previo["scores"]
        n_b = len(cortes) + 1
        a = pd.DataFrame({"id": ant[col_id], "b_ant": asignar_deciles(ant["prob"], cortes)}).drop_duplicates("id")
        b = pd.DataFrame({"id": post[col_id], "b_act": asignar_deciles(prob, cortes)}).drop_duplicates("id")
        df = a.merge(b, on="id", how="inner")
        mtz = pd.crosstab(df["b_ant"], df["b_act"], normalize="index") * 100
        mtz = mtz.reindex(index=range(1, n_b + 1), columns=range(1, n_b + 1), fill_value=0)
        se_mantiene = float(np.diag(mtz).mean())
        filas.append(_fila(ctx, 1, "migracion", "pct_se_mantiene_bucket", se_mantiene))
        filas.append(_fila(ctx, 1, "migracion", "n_clientes_comunes", len(df)))
        base = previo.get("se_mantiene")
        if base is not None:
            dv = se_mantiene - base
            filas.append(_fila(ctx, 1, "migracion", "variacion_diagonal_pp", dv,
                               semaforo(abs(dv), *m["migracion_pp"])))
        for i in range(1, n_b + 1):
            fila = mtz.loc[i]
            filas.append(_fila(ctx, 1, "migracion", "pct_sube_bucket", float(fila[fila.index > i].sum()), "info", f"bucket_{i}"))
            filas.append(_fila(ctx, 1, "migracion", "pct_baja_bucket", float(fila[fila.index < i].sum()), "info", f"bucket_{i}"))
    else:
        filas.append(_fila(ctx, 1, "migracion", "pct_se_mantiene_bucket", None, "info"))
    return filas


def drift_grupos(ctx: Dict[str, Any], post: pd.DataFrame) -> List[Dict[str, Any]]:
    """PSI de los grupos de ejecucion con los cortes fijos de puntuacion de la referencia."""
    cfg, ref = ctx["cfg"], ctx["ref"]
    eps = float(cfg["monitoreo_drift"].get("epsilon", 1e-6))
    n_g = len(cfg["posprocesamiento"]["dist_ge"]) - 1
    g = asignar_grupos_referencia(post["puntuacion_tlv"].to_numpy(), ref["grupos"]["cortes_puntuacion"], n_g)
    act = proporciones_enteros(g, list(range(1, n_g + 1)))
    v = psi(ref["grupos"]["dist"], act, eps)
    filas = [_fila(ctx, 1, "grupos", "psi_grupos_ejecucion", v, semaforo(v, *cfg["monitoreo"]["psi"]))]
    for i, (x, y) in enumerate(zip(act, ref["grupos"]["dist"]), start=1):
        filas.append(_fila(ctx, 1, "grupos", "pct_clientes_grupo", x * 100, "info", f"grupo_{i}"))
    return filas


def operativo(ctx: Dict[str, Any], meta: Dict[str, Any], compute: Dict[str, Any],
              df_crudo: pd.DataFrame | None = None) -> List[Dict[str, Any]]:
    """Control de ejecucion: volumen, fecha esperada, duracion, CPU y RAM (umbrales de la P3),
    duplicados en la entrada y reintentos del DAG de inferencia (tablero S13)."""
    from src.monitoring import contar_filas_csv
    from src.drive import ruta_mes
    cfg, ref = ctx["cfg"], ctx["ref"]
    ut = cfg["monitoreo_drift"]["umbrales_tecnologicos"]
    mes = ctx["mes"]
    filas = []
    ruta_prev = ruta_mes(cfg, numero_mes(mes) - 1)
    n_prev = contar_filas_csv(ruta_prev) if os.path.exists(ruta_prev) else None
    filas.append(_fila(ctx, 1, "operativo", "n_filas", meta["n_filas"]))
    if n_prev:
        # Conteo del mes anterior: el tablero muestra "llegaron N frente a M" (feedback del avance)
        filas.append(_fila(ctx, 1, "operativo", "n_filas_mes_anterior", n_prev))
        var = (meta["n_filas"] - n_prev) / n_prev * 100
        filas.append(_fila(ctx, 1, "operativo", "variacion_volumen_pct", var,
                           semaforo(abs(var), *ut["variacion_filas_pct"])))
    base_mes, base_fecha = next(iter(ref["fechas_referencia"].items()))
    base = int(base_fecha)
    total = (base // 10000) * 12 + (base // 100) % 100 - 1 + numero_mes(mes) - numero_mes(base_mes)
    esperada = (total // 12) * 10000 + (total % 12 + 1) * 100 + base % 100
    filas.append(_fila(ctx, 1, "operativo", "fecha_datos_coincide", int(meta["fecha"] == esperada),
                       "verde" if meta["fecha"] == esperada else "rojo"))
    tareas = compute.get("tareas_dag", {})
    t_total = sum(t.get("tiempo_s", 0) for t in tareas.values())
    cpu = max([t.get("cpu_percent", 0) for t in tareas.values()] or [0])
    ram = max([t.get("ram_percent", 0) for t in tareas.values()] or [0])
    filas += [_fila(ctx, 1, "operativo", "duracion_inferencia_s", t_total, semaforo(t_total, *ut["tiempo_total_s"])),
              _fila(ctx, 1, "operativo", "cpu_pct_max", cpu, semaforo(cpu, *ut["cpu_pct"])),
              _fila(ctx, 1, "operativo", "ram_pct_max", ram, semaforo(ram, *ut["ram_pct"]))]
    # Duracion frente a la mediana de los meses anteriores (tablero del profesor:
    # "duracion <= 1.5 x mediana; ambar hasta 2 x, rojo encima")
    mediana = mediana_duracion_previa(cfg, mes)
    if mediana and t_total > 0:
        filas.append(_fila(ctx, 1, "operativo", "duracion_mediana_previa_s", mediana))
        ratio = t_total / mediana
        filas.append(_fila(ctx, 1, "operativo", "duracion_vs_mediana", ratio,
                           semaforo(ratio, *ut["duracion_vs_mediana"])))
    # Tablero del profesor (docs/TABLERO): "reintentos y duplicados en ambar desde el primer caso"
    if df_crudo is not None and len(df_crudo):
        col_id = cfg["inference"]["columna_id"]
        dup = float(df_crudo.duplicated(subset=[col_id]).mean() * 100)
        filas.append(_fila(ctx, 1, "operativo", "duplicados_pct", dup,
                           "rojo" if dup >= ut["duplicados_pct"][1] else "ambar" if dup > ut["duplicados_pct"][0]
                           else "verde"))
    if tareas and all("intento" in t for t in tareas.values()):
        # Cada tarea guarda su numero de intento (inference_dag._monitorizada); 1 = sin reintento
        reint = sum(max(int(t["intento"]) - 1, 0) for t in tareas.values())
        filas.append(_fila(ctx, 1, "operativo", "reintentos_inferencia", reint,
                           "ambar" if reint > ut["reintentos"] else "verde"))
    return filas


def mediana_duracion_previa(cfg: Dict[str, Any], mes: str) -> float | None:
    """Mediana de la duracion de la inferencia en los meses anteriores a ``mes``.

    Lee el historico del nivel 1; None si todavia no hay meses anteriores.
    """
    h = leer_historico(cfg, 1)
    if h is None or h.empty:
        return None
    d = h[(h["indicador"] == "duracion_inferencia_s") & (h["fecha"].astype(str) != mes)]
    d = d[d["fecha"].astype(str).map(numero_mes) < numero_mes(mes)]
    valores = pd.to_numeric(d["valor"], errors="coerce").dropna()
    valores = valores[valores > 0]
    return float(valores.median()) if len(valores) else None


# =============================================================================
# Nivel 2 — cuando madura el target (rezago)
# =============================================================================

def performance_y_negocio(ctx: Dict[str, Any], mes_medido: str, post: pd.DataFrame,
                          X: pd.DataFrame, y: np.ndarray, historico_lvl2: pd.DataFrame | None) -> List[Dict[str, Any]]:
    """Indicadores directos del enunciado 4.3 sobre el mes cuyo target ya llego."""
    from sklearn.metrics import roc_auc_score
    cfg, ref, refm = ctx["cfg"], ctx["ref"], ctx["refm"]
    m = cfg["monitoreo"]
    f = lambda ind, val, est="info", var="", dim="performance": _fila(ctx, 2, dim, ind, val, est, var, mes_medido)
    prob = post["prob"].to_numpy()
    filas = []

    # Performance frente al backtest (Gini = 2 x AUC - 1)
    gini = 2 * roc_auc_score(y, prob) - 1
    gini_ref = float(ref["gini_referencia"])
    caida = (gini_ref - gini) * 100
    filas.append(f("gini_pct", gini * 100, "rojo" if gini * 100 < m["gini_banda"][0]
                   else "ambar" if gini * 100 < m["gini_banda"][1] else "verde"))
    filas.append(f("gini_caida_pts", caida, semaforo(caida, *m["gini_caida_pts"])))
    filas.append(f("gini_referencia_pct", gini_ref * 100))

    # Calibracion O/E global y por decil
    def _estado_oe(r):
        if r is None:
            return "info"
        if m["oe_verde"][0] <= r <= m["oe_verde"][1]:
            return "verde"
        return "ambar" if m["oe_ambar"][0] <= r <= m["oe_ambar"][1] else "rojo"
    oe = float(y.mean() / prob.mean()) if prob.mean() > 0 else None
    filas.append(f("oe_global", oe, _estado_oe(oe)))
    dec = asignar_deciles(prob, ref["score"]["cortes"])
    for d in sorted(set(dec)):
        msk = dec == d
        r = float(y[msk].mean() / prob[msk].mean()) if prob[msk].mean() > 0 else None
        filas.append(f("oe_decil", r, _estado_oe(r) if msk.sum() >= m["min_clientes_tramo"] else "info", f"decil_{d}"))

    # Relacion variable-target (top 5 por importancia)
    for col, t_ref in refm["tramos_var_target"].items():
        t = asignar_deciles(X[col], t_ref["cortes"])
        act = pd.DataFrame({"t": t, "y": y}).groupby("t")["y"].mean()
        relevantes = [k for k, p in t_ref["pct"].items() if p * 100 >= m["tramo_relevante_pct"]]
        max_rel, cambio_orden = 0.0, False
        for k in relevantes:
            base, actual = t_ref["tasa"][k], act.get(int(k))
            if actual is not None and base > 0:
                max_rel = max(max_rel, abs(actual - base) / base)
        orden_ref = sorted(relevantes, key=lambda k: t_ref["tasa"][k])
        orden_act = sorted([k for k in relevantes if int(k) in act.index], key=lambda k: act[int(k)])
        cambio_orden = orden_ref != orden_act
        estado = "rojo" if (cambio_orden or max_rel > m["var_target_rel"]) else "verde"
        filas.append(f("var_target_max_dif_relativa_pct", max_rel * 100, estado, col))
        filas.append(f("var_target_cambio_orden", int(cambio_orden), "rojo" if cambio_orden else "verde", col))

    # Orden de los grupos de ejecucion: % de pares en que el superior vende mas
    tasas = pd.DataFrame({"g": post["grupo_ejec_tlv"].astype(int), "y": y}).groupby("g")["y"].mean().sort_index()
    gr = list(tasas.index)
    pares = [(i, j) for a_, i in enumerate(gr) for j in gr[a_ + 1:]]
    ok = sum(1 for i, j in pares if tasas[i] > tasas[j])
    pct_orden = ok / len(pares) * 100 if pares else 100.0
    filas.append(f("orden_grupos_pct", pct_orden,
                   "rojo" if pct_orden < m["orden_grupos_pct"][1] else "ambar" if pct_orden < m["orden_grupos_pct"][0] else "verde"))
    for g_, tasa in tasas.items():
        filas.append(f("tasa_venta_grupo_pct", tasa * 100, "info", f"grupo_{g_}"))
    # Leads gestionados y vendidos por grupo (tablero S13, Performance III)
    leads = leads_por_grupo(post["grupo_ejec_tlv"], y)
    for g_, n_g, v_g in zip(leads["grupos"], leads["gestionados"], leads["vendidos"]):
        filas.append(f("leads_gestionados_grupo", n_g, "info", f"grupo_{g_}"))
        filas.append(f("leads_vendidos_grupo", v_g, "info", f"grupo_{g_}"))
    filas.append(f("leads_gestionados", sum(leads["gestionados"])))
    filas.append(f("leads_vendidos", sum(leads["vendidos"])))

    # Valor de negocio: caida sostenida dos meses frente a la referencia
    neg = valor_negocio(cfg, prob, post["puntuacion_tlv"].to_numpy(), y)
    base = refm["negocio"]["valor_incremental_por_cliente"]
    cae = neg["valor_incremental_por_cliente"] < base * (1 - m["negocio_caida_relativa"])
    meses_caida = 1 if cae else 0
    if cae and historico_lvl2 is not None and len(historico_lvl2):
        prev = historico_lvl2[(historico_lvl2["indicador"] == "negocio_cae_vs_referencia")
                              & (historico_lvl2["modelo"] == ctx["modelo"])
                              & (historico_lvl2["fecha"] == f"p{numero_mes(mes_medido) - 1}")]
        if len(prev) and float(prev["valor"].iloc[-1]) == 1:
            meses_caida = 2
    est_neg = "rojo" if meses_caida >= m["negocio_meses_sostenida"] else "ambar" if cae else "verde"
    filas += [f("intentos_top20", neg["n_top"], "info", dim="negocio"),
              f("exitos_top20", neg["ventas_top"], "info", dim="negocio"),
              f("tasa_top20_pct", neg["tasa_top_pct"], "info", dim="negocio"),
              f("tasa_azar_pct", neg["tasa_azar_pct"], "info", dim="negocio"),
              f("ganancia_real_top20", neg["ganancia_real"], "info", dim="negocio"),
              f("ganancia_esperada_top20", neg["ganancia_esperada"], "info", dim="negocio"),
              f("ratio_real_esperada_top20", neg["ratio_real_esperada"], "info", dim="negocio"),
              f("valor_incremental_vs_azar", neg["valor_incremental"], "info", dim="negocio"),
              f("valor_incremental_por_cliente", neg["valor_incremental_por_cliente"], est_neg, dim="negocio"),
              f("negocio_cae_vs_referencia", int(cae), est_neg, dim="negocio")]
    return filas


# =============================================================================
# Diagnostico cruzado (enunciado 4.3) e historico
# =============================================================================

def diagnostico_cruzado(cfg: Dict[str, Any], lvl1_mes: pd.DataFrame, lvl2_mes: pd.DataFrame) -> Dict[str, Any]:
    """Cruza drift (datos o score) con performance real del mismo mes.

    Drift: algun indicador de ``monitoreo.diagnostico.drift`` en ambar o rojo.
    Performance cae: algun indicador de ``monitoreo.diagnostico.performance`` en rojo.
    """
    d = cfg["monitoreo"]["diagnostico"]
    def _estado(df, indicadores):
        sub = df[(df["indicador"].isin(indicadores)) & (df["variable"].fillna("") == "")]
        return peor_estado(sub["estado"].tolist())
    con_drift = _estado(lvl1_mes, d["drift"]) in ("ambar", "rojo")
    cae = _estado(lvl2_mes, d["performance"]) == "rojo"
    clave = ("con_drift" if con_drift else "sin_drift") + "__" + ("cae" if cae else "estable")
    return {"con_drift": con_drift, "performance_cae": cae, "caso": clave, **d["casos"][clave]}


def guardar_historico(cfg: Dict[str, Any], nivel: int, filas: pd.DataFrame) -> str:
    """Agrega filas al historico; si la llave fecha + modelo ya existe, la reemplaza."""
    ruta = os.path.join(directorio_monitoreo(cfg), f"historico_mon_lvl_{nivel}.csv")
    if len(filas) == 0:
        return ruta
    if os.path.exists(ruta):
        hist = pd.read_csv(ruta)
        llaves = set(zip(filas["fecha"], filas["modelo"]))
        hist = hist[[(f, m) not in llaves for f, m in zip(hist["fecha"], hist["modelo"])]]
        filas = pd.concat([hist, filas], ignore_index=True)
    filas = filas.assign(_n=filas["fecha"].map(numero_mes)).sort_values(["_n", "dimension"]).drop(columns="_n")
    filas.to_csv(ruta, index=False)
    return ruta


def leer_historico(cfg: Dict[str, Any], nivel: int) -> pd.DataFrame | None:
    ruta = os.path.join(directorio_monitoreo(cfg), f"historico_mon_lvl_{nivel}.csv")
    return pd.read_csv(ruta) if os.path.exists(ruta) else None


# =============================================================================
# Politica de gatillo del challenger (enunciado 4.1 y 4.3; D20)
# =============================================================================

def historial_diagnosticos(cfg: Dict[str, Any], modelo: str) -> Dict[str, Dict[str, Any]]:
    """Diagnosticos cruzados ya calculados, por mes medido, del mismo champion.

    Lee ``data/monitoring/<mes>/diagnostico_<mes>.json``. Solo cuenta el modelo
    indicado: los meses de un champion anterior no confirman nada del actual.
    """
    salida: Dict[str, Dict[str, Any]] = {}
    for ruta in Path(directorio_monitoreo(cfg)).glob("p*/diagnostico_p*.json"):
        with open(ruta, "r", encoding="utf-8") as f:
            rep = json.load(f)
        if not rep.get("nivel_2") or not rep.get("diagnostico"):
            continue
        if rep["nivel_2"].get("modelo_medido", rep.get("modelo")) != modelo:
            continue
        salida[rep["nivel_2"]["mes_medido"]] = {
            "caso": rep["diagnostico"]["caso"],
            "diagnostico": rep["diagnostico"]["diagnostico"],
            "gini_caida_pts": rep["nivel_2"].get("gini_caida_pts"),
        }
    return salida


def ruta_pendiente(cfg: Dict[str, Any]) -> str:
    """Marca de challenger pendiente: la crea el gatillo y la borra la decision (fase 6)."""
    return os.path.join(directorio_monitoreo(cfg), "challenger_pendiente.json")


def evaluar_gatillo(cfg: Dict[str, Any], mes: str, modelo: str,
                    historial: Dict[str, Dict[str, Any]], pendiente: Dict[str, Any] | None) -> Dict[str, Any]:
    """Aplica las reglas de ``monitoreo.gatillo`` sobre el ultimo mes medido.

    Regla 1: el caso del diagnostico cruzado esta en ``casos`` durante
    ``meses_confirmacion`` meses medidos seguidos.
    Regla 2: la caida de Gini del mes medido es >= ``gini_caida_inmediata_pts``.
    Regla 3: si hay un challenger pendiente (``bloquear_si_pendiente``), no se dispara.
    """
    g = cfg["monitoreo"]["gatillo"]
    rezago = int(cfg["monitoreo"]["rezago_target_meses"])
    n_medido = numero_mes(mes) - rezago
    mes_medido = f"p{n_medido}"
    base = {"mes": mes, "mes_medido": mes_medido, "modelo": modelo, "politica": g,
            "disparado": False, "regla": None, "bloqueado": False}

    if mes_medido not in historial:
        return {**base, "motivo": f"Sin performance de {mes_medido} medida para {modelo} (aun sin target, o lo "
                                  f"puntuo otra version): el gatillo de este champion cuenta solo sus propios meses."}

    k = int(g["meses_confirmacion"])
    ventana = [f"p{n_medido - i}" for i in range(k - 1, -1, -1)]
    casos = [historial.get(m, {}).get("caso") for m in ventana]
    regla1 = all(c in g["casos"] for c in casos)
    caida = historial[mes_medido].get("gini_caida_pts")
    regla2 = caida is not None and caida >= float(g["gini_caida_inmediata_pts"])
    evidencia = {m: historial.get(m, {}).get("diagnostico", "sin medicion") for m in ventana}
    base.update({"ventana": ventana, "evidencia": evidencia, "gini_caida_pts": caida})

    if not (regla1 or regla2):
        return {**base, "motivo": f"No se cumple la politica: casos {dict(zip(ventana, casos))}; "
                                  f"caida de Gini {caida} pts < {g['gini_caida_inmediata_pts']}."}
    regla = ("regla_1_confirmacion" if regla1 else "regla_2_caida_gini")
    motivo = (f"Concept drift confirmado en {k} meses medidos seguidos ({', '.join(ventana)})." if regla1 else
              f"Caida de Gini de {caida:.2f} pts en {mes_medido} (>= {g['gini_caida_inmediata_pts']}).")
    if g.get("bloquear_si_pendiente", True) and pendiente and pendiente.get("mes") != mes:
        return {**base, "regla": regla, "bloqueado": True,
                "motivo": f"{motivo} No se dispara: ya hay un challenger pendiente desde {pendiente['mes']}."}
    return {**base, "disparado": True, "regla": regla, "motivo": motivo + " Se dispara el challenger."}
