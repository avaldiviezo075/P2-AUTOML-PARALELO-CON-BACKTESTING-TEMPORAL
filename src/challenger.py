"""Challenger: ventana de datos, comparacion con el champion y decision (fase 5; D21).

Enunciado 4.1 (estrategia de reemplazo): "como compite el challenger con el
champion (ventana de datos, backtest, comparacion en la metrica de negocio ...)
y que pasa si pierde. Cada decision queda trazada en el gestor de experimentos".
El margen de aceptacion se declara en ``config.yaml`` (``monitoreo.challenger``).

Flujo:
  monitoreo (gatillo disparado al medir pC) -> automl_venta_financiera en modo
  challenger (entrena p(C-6)..p(C-2), backtest y calibracion en p(C-1), alias
  @challenger) -> ``comparar_y_decidir``: champion y challenger puntuan pC, que
  ninguno vio, y se aplica la politica de aceptacion.
  * Pierde: se quita @challenger, el champion sigue y se libera el gatillo.
  * Gana: @challenger queda esperando la aprobacion humana (fase 6).
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any, Dict

import numpy as np
import pandas as pd

from src.monitoreo import directorio_monitoreo, numero_mes, ruta_pendiente, valor_negocio


def ventana_challenger(cfg: Dict[str, Any], mes_comparacion: str) -> Dict[str, Any]:
    """Meses de entrenamiento y de referencia del challenger.

    Mismo esquema que el champion (``ventana_meses`` meses + 1 de referencia),
    corrido para terminar justo antes del mes de comparacion.

    Args:
        cfg: Configuracion completa.
        mes_comparacion: Ultimo mes con target (el mes medido que disparo el gatillo).

    Returns:
        ``{"periodos_entrenamiento": [...], "periodo_referencia": N}``.
    """
    c = numero_mes(mes_comparacion)
    v = int(cfg["monitoreo"]["challenger"]["ventana_meses"])
    ref = c - 1
    if ref - v < 1:
        raise ValueError(f"No hay {v} meses antes de p{ref} para entrenar el challenger.")
    return {"periodos_entrenamiento": list(range(ref - v, ref)), "periodo_referencia": ref}


def _evaluar(cfg: Dict[str, Any], modelo: Dict[str, Any], ref: Dict[str, Any],
             raw: pd.DataFrame, y: np.ndarray) -> Dict[str, Any]:
    """Gini, O/E y metrica de negocio de un modelo en el mes de comparacion.

    Mismas formulas que el monitoreo nivel 2 (``performance_y_negocio``).
    """
    from sklearn.metrics import roc_auc_score
    from src.inference import generar_scores, preprocesar_mes
    from src.posprocessing import calcular_puntuacion

    objetivo = cfg.get("columna_objetivo", "target")
    X = preprocesar_mes(cfg, raw.drop(columns=[objetivo]), modelo["preprocesador"])
    prob = generar_scores(modelo["modelo"], X, ref["calibrador"])
    punt = calcular_puntuacion(raw, prob, cfg)["puntuacion_tlv"].to_numpy()
    neg = valor_negocio(cfg, prob, punt, y)
    return {
        "version": modelo["version"], "algoritmo": modelo["nombre"],
        "periodos_entrenamiento": modelo["referencia_bt"].get("periodos_entrenamiento"),
        "periodo_referencia": modelo["referencia_bt"].get("periodo_referencia"),
        "gini_pct": round(float((2 * roc_auc_score(y, prob) - 1) * 100), 4),
        "oe_global": round(float(y.mean() / prob.mean()), 4) if prob.mean() > 0 else None,
        "ganancia_real_top": neg["ganancia_real"],
        "valor_incremental": neg["valor_incremental"],
        "tasa_top_pct": neg["tasa_top_pct"],
    }


def aplicar_politica(cfg: Dict[str, Any], champ: Dict[str, Any], chall: Dict[str, Any]) -> Dict[str, Any]:
    """Politica de aceptacion de ``monitoreo.challenger.aceptacion``: gana si cumple todo."""
    a = cfg["monitoreo"]["challenger"]["aceptacion"]
    oe_v = cfg["monitoreo"]["oe_verde"]
    criterios = {
        "gini": {"regla": f"Gini challenger >= Gini champion + {a['gini_margen_pts']} pts",
                 "challenger": chall["gini_pct"], "umbral": round(champ["gini_pct"] + float(a["gini_margen_pts"]), 4),
                 "cumple": chall["gini_pct"] >= champ["gini_pct"] + float(a["gini_margen_pts"])},
    }
    if a.get("oe_en_verde", True):
        oe = chall["oe_global"]
        criterios["calibracion"] = {"regla": f"O/E challenger en {oe_v}", "challenger": oe, "umbral": oe_v,
                                    "cumple": oe is not None and oe_v[0] <= oe <= oe_v[1]}
    if a.get("negocio_no_peor", True):
        criterios["negocio"] = {"regla": "Ganancia real del top 20 % challenger >= champion",
                                "challenger": chall["ganancia_real_top"], "umbral": champ["ganancia_real_top"],
                                "cumple": chall["ganancia_real_top"] >= champ["ganancia_real_top"]}
    gana = all(c["cumple"] for c in criterios.values())
    fallan = [k for k, c in criterios.items() if not c["cumple"]]
    motivo = ("Cumple toda la politica de aceptacion: queda @challenger esperando aprobacion humana."
              if gana else f"No cumple: {', '.join(fallan)}. Se rechaza; el champion sigue.")
    return {"resultado": "gana" if gana else "pierde", "criterios": criterios, "motivo": motivo}


def comparar_y_decidir(cfg_run: Dict[str, Any], version_challenger: str, dag_run_id: str) -> Dict[str, Any]:
    """Compara champion y challenger en el mes de comparacion y ejecuta la decision.

    Args:
        cfg_run: Configuracion de la corrida challenger (``mes_comparacion``, ``origen_gatillo``).
        version_challenger: Version registrada con alias @challenger.
        dag_run_id: Corrida de Airflow (trazabilidad).

    Returns:
        Decision con las metricas de ambos modelos y los criterios.
    """
    from mlflow.tracking import MlflowClient
    from src.drive import asegurar_mes
    from src.inference import _iniciar_mlflow, cargar_campeon, cargar_config, construir_referencia

    cfg = cargar_config()  # configuracion base (rutas de inferencia y monitoreo)
    mcfg = cfg["mlflow"]
    nombre_reg = mcfg["modelo_registrado"]
    alias_ch = mcfg.get("alias_challenger", "challenger")
    mes_c = cfg_run["mes_comparacion"]

    champ = cargar_campeon(cfg)
    chall = cargar_campeon(cfg, version=version_challenger)
    chall["alias"] = alias_ch
    ref_champ = construir_referencia(cfg, champ)
    ref_chall = construir_referencia(cfg, chall)  # calibra en su propio mes de referencia

    objetivo = cfg.get("columna_objetivo", "target")
    raw = pd.read_csv(asegurar_mes(cfg, numero_mes(mes_c)))
    y = raw[objetivo].astype(int).to_numpy()
    m_champ = _evaluar(cfg, champ, ref_champ, raw, y)
    m_chall = _evaluar(cfg, chall, ref_chall, raw, y)
    politica = aplicar_politica(cfg, m_champ, m_chall)

    decision = {
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "origen_gatillo": cfg_run.get("origen_gatillo"), "mes_comparacion": mes_c,
        "airflow_dag_run_id": dag_run_id,
        "demostracion": cfg_run.get("demostracion"),
        "politica": cfg["monitoreo"]["challenger"],
        "champion": m_champ, "challenger": m_chall, **politica,
    }
    carpeta = os.path.join(directorio_monitoreo(cfg), "challenger")
    os.makedirs(carpeta, exist_ok=True)
    ruta = os.path.join(carpeta, f"comparacion_v{version_challenger}.json")
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(decision, f, indent=2, ensure_ascii=False)

    # Trazabilidad en MLflow (enunciado 4.1: cada decision queda trazada)
    mlflow = _iniciar_mlflow(cfg)
    with mlflow.start_run(run_name=f"comparacion_v{m_champ['version']}_vs_v{version_challenger}_{mes_c}") as run:
        mlflow.set_tags({"etapa": "comparacion_challenger", "mes_comparacion": mes_c,
                         "origen_gatillo": str(cfg_run.get("origen_gatillo")),
                         "version_champion": m_champ["version"], "version_challenger": version_challenger,
                         "resultado": politica["resultado"], "motivo": politica["motivo"],
                         "politica_gini_margen_pts": str(cfg["monitoreo"]["challenger"]["aceptacion"]["gini_margen_pts"]),
                         "demostracion": str(cfg_run.get("demostracion") or "no"),
                         "airflow_dag_run_id": dag_run_id})
        for rol, m in (("champion", m_champ), ("challenger", m_chall)):
            mlflow.log_metrics({f"{rol}_{k}": v for k, v in m.items()
                                if k in ("gini_pct", "oe_global", "ganancia_real_top", "valor_incremental")
                                and v is not None})
        mlflow.log_artifact(ruta, artifact_path="challenger")
        decision["mlflow_run_id"] = run.info.run_id

    client = MlflowClient()
    client.set_model_version_tag(nombre_reg, version_challenger, "comparacion", politica["resultado"])
    client.set_model_version_tag(nombre_reg, version_challenger, "comparacion_run_id", decision["mlflow_run_id"])

    pendiente = ruta_pendiente(cfg)
    if politica["resultado"] == "pierde":
        # Que pasa si pierde: fuera el alias, el champion sigue y el gatillo queda libre
        client.delete_registered_model_alias(nombre_reg, alias_ch)
        client.set_model_version_tag(nombre_reg, version_challenger, "decision", "rechazado_por_politica")
        if os.path.exists(pendiente):
            os.remove(pendiente)
    else:
        estado = {}
        if os.path.exists(pendiente):
            with open(pendiente, "r", encoding="utf-8") as f:
                estado = json.load(f)
        estado.update({"estado": "esperando_aprobacion", "version_challenger": version_challenger,
                       "comparacion": ruta, "comparacion_run_id": decision["mlflow_run_id"]})
        with open(pendiente, "w", encoding="utf-8") as f:
            json.dump(estado, f, indent=2)
        if cfg["monitoreo"]["challenger"].get("modo_aprobacion", "manual") == "automatico":
            decision["aprobacion"] = aprobar(cfg, version_challenger, "automatico",
                                             "modo_aprobacion: automatico (gano la politica)")
    return decision


# =============================================================================
# CD: aprobacion, rechazo y reversion (fase 6; enunciado 4.1 y seccion CD/CT)
# =============================================================================

def _registry(cfg: Dict[str, Any]):
    from mlflow.tracking import MlflowClient
    from src.inference import _configurar_tracking
    _configurar_tracking(cfg)
    m = cfg["mlflow"]
    return (MlflowClient(), m["modelo_registrado"], m.get("alias_champion", "champion"),
            m.get("alias_challenger", "challenger"), m.get("alias_champion_anterior", "champion_anterior"))


def _version_alias(client, nombre: str, alias: str) -> str | None:
    try:
        return str(client.get_model_version_by_alias(nombre, alias).version)
    except Exception:
        return None


def registrar_evento(cfg: Dict[str, Any], evento: Dict[str, Any]) -> Dict[str, Any]:
    """Traza una accion del CD: run de MLflow (etapa=cd_aprobacion) e historial local."""
    from src.inference import _iniciar_mlflow
    evento = {"fecha": datetime.now().isoformat(timespec="seconds"), **evento}
    mlflow = _iniciar_mlflow(cfg)
    with mlflow.start_run(run_name=f"cd_{evento['accion']}_v{evento.get('version', '')}") as run:
        mlflow.set_tags({"etapa": "cd_aprobacion", **{k: str(v)[:4900] for k, v in evento.items()}})
        evento["mlflow_run_id"] = run.info.run_id
    carpeta = os.path.join(directorio_monitoreo(cfg), "challenger")
    os.makedirs(carpeta, exist_ok=True)
    ruta = os.path.join(carpeta, "historial_champion.json")
    hist = []
    if os.path.exists(ruta):
        with open(ruta, "r", encoding="utf-8") as f:
            hist = json.load(f)
    hist.append(evento)
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(hist, f, indent=2, ensure_ascii=False)
    return evento


def aprobar(cfg: Dict[str, Any], version: str, responsable: str, motivo: str = "") -> Dict[str, Any]:
    """Mueve @champion a ``version``; la version saliente queda en @champion_anterior.

    Solo se aprueba un challenger que **gano** la politica de aceptacion (tag
    ``comparacion = gana``). El reemplazo del champion es una politica; la
    persona responsable da el doble check sobre un challenger que ya la supero
    (PDF Arquitecturas S14: "solo lo reemplaza si la supera"; clase 13: "puedes
    tener un modelo que le gane al modelo actual en todos los aspectos, pero
    igual alguien tiene que dar el doble check manual").
    """
    client, nombre, a_champ, a_chall, a_prev = _registry(cfg)
    version = str(version)
    tags = client.get_model_version(nombre, version).tags or {}
    if "comparacion" not in tags:
        raise ValueError(f"v{version} no paso por la comparacion champion/challenger: no se puede aprobar.")
    if tags["comparacion"] != "gana":
        raise ValueError(f"v{version} no supero la politica de aceptacion (comparacion="
                         f"{tags['comparacion']}): no se puede aprobar.")
    actual = _version_alias(client, nombre, a_champ)
    if actual == version:
        raise ValueError(f"v{version} ya es @{a_champ}.")

    if actual:
        client.set_registered_model_alias(nombre, a_prev, actual)
    client.set_registered_model_alias(nombre, a_champ, version)
    if _version_alias(client, nombre, a_chall) == version:
        client.delete_registered_model_alias(nombre, a_chall)
    decision = "aprobado"
    client.set_model_version_tag(nombre, version, "decision", decision)
    client.set_model_version_tag(nombre, version, "responsable", responsable)
    if os.path.exists(ruta_pendiente(cfg)):
        os.remove(ruta_pendiente(cfg))
    return registrar_evento(cfg, {"accion": "aprobar", "version": version, "champion_saliente": actual,
                                  "decision": decision, "resultado_politica": tags["comparacion"],
                                  "responsable": responsable, "motivo": motivo})


def rechazar(cfg: Dict[str, Any], version: str, responsable: str, motivo: str = "") -> Dict[str, Any]:
    """La persona responsable rechaza el challenger: fuera @challenger y se libera el gatillo."""
    client, nombre, _, a_chall, _ = _registry(cfg)
    version = str(version)
    if _version_alias(client, nombre, a_chall) == version:
        client.delete_registered_model_alias(nombre, a_chall)
    client.set_model_version_tag(nombre, version, "decision", "rechazado_por_responsable")
    if os.path.exists(ruta_pendiente(cfg)):
        os.remove(ruta_pendiente(cfg))
    return registrar_evento(cfg, {"accion": "rechazar", "version": version,
                                  "responsable": responsable, "motivo": motivo})


def revertir(cfg: Dict[str, Any], responsable: str, motivo: str = "") -> Dict[str, Any]:
    """Reversion: @champion vuelve a @champion_anterior en un solo paso, sin reentrenar."""
    client, nombre, a_champ, _, a_prev = _registry(cfg)
    anterior = _version_alias(client, nombre, a_prev)
    if anterior is None:
        raise ValueError(f"No hay @{a_prev}: no hay a que version revertir.")
    actual = _version_alias(client, nombre, a_champ)
    client.set_registered_model_alias(nombre, a_champ, anterior)
    client.delete_registered_model_alias(nombre, a_prev)
    if actual:
        client.set_model_version_tag(nombre, actual, "decision", "revertido")
    return registrar_evento(cfg, {"accion": "revertir", "version": anterior, "champion_saliente": actual,
                                  "responsable": responsable, "motivo": motivo})
