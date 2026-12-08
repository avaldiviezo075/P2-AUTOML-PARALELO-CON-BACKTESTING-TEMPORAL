"""DAG de monitoreo de data drift y concept drift - Proyecto Final (fase 3).

Lo dispara el DAG de inferencia al terminar (TriggerDagRunOperator,
wait_for_completion=False), con ``conf = {"mes": "pN"}``. Misma forma que el
DAG de monitoreo del repo del profesor: una preparacion, etapas en paralelo
(LocalExecutor) y una consolidacion.

  preparar ─┬─ drift_variables  (nivel 1: PSI/KL crudo y preprocesado, nulos, PSI ponderado)
            ├─ drift_score      (nivel 1: PSI del score, buckets y matriz de migracion)
            ├─ drift_grupos     (nivel 1: PSI de los grupos de ejecucion)
            ├─ operativo        (nivel 1: volumen, fecha, duracion, CPU, RAM)
            └─ performance      (nivel 2: Gini, O/E, variable-target, orden de grupos, valor de negocio)
  → consolidar (mon_lvl_1 / mon_lvl_2, historico, diagnostico cruzado, MLflow)
  → evaluar_gatillo (politica monitoreo.gatillo de config.yaml -> gatillo_<mes>.json; fase 4)
  → hay_gatillo → disparar_challenger (automl_venta_financiera en modo challenger; fase 5)
  → generar_tablero (reports/index.html; fase 7, en paralelo con hay_gatillo)

Nivel 2 usa el target con rezago (``monitoreo.rezago_target_meses``): al
monitorear pM se mide la performance de p(M - rezago), cuyo target ya llego.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import yaml
from airflow import DAG
from airflow.operators.python import PythonOperator, ShortCircuitOperator
from airflow.operators.trigger_dagrun import TriggerDagRunOperator

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def _cfg() -> dict:
    from src.inference import cargar_config
    return cargar_config()


def _mes(ctx: dict, cfg: dict) -> str:
    conf = getattr(ctx["dag_run"], "conf", None) or {}
    return str(conf.get("mes") or cfg["inference"]["mes"])


def _trabajo(cfg: dict, mes: str) -> str:
    from src.monitoreo import directorio_monitoreo
    d = os.path.join(directorio_monitoreo(cfg, mes), "_trabajo")
    os.makedirs(d, exist_ok=True)
    return d


def _contexto(cfg: dict, mes: str, medido: bool = False) -> dict:
    """Contexto comun de las etapas (lo escribe ``preparar``).

    Con ``medido=True`` usa la referencia y el nombre del modelo que puntuo el mes
    medido (nivel 2): tras un cambio de champion puede ser otra version.
    """
    with open(os.path.join(_trabajo(cfg, mes), "contexto.json"), "r", encoding="utf-8") as f:
        c = json.load(f)
    if medido and c.get("ref_dir_medido"):
        c = {**c, "ref_dir": c["ref_dir_medido"], "modelo": c["modelo_medido"]}
    with open(os.path.join(c["ref_dir"], "referencia_resumen.json"), "r", encoding="utf-8") as f:
        ref = json.load(f)
    with open(os.path.join(c["ref_dir"], "referencia_monitoreo.json"), "r", encoding="utf-8") as f:
        refm = json.load(f)
    return {**c, "cfg": cfg, "ref": ref, "refm": refm}


def _guardar(cfg: dict, mes: str, nombre: str, filas: list) -> None:
    from src.monitoreo import COLUMNAS
    pd.DataFrame(filas, columns=COLUMNAS).to_csv(os.path.join(_trabajo(cfg, mes), f"{nombre}.csv"), index=False)


def _preprocesar(cfg: dict, ctx: dict, df: pd.DataFrame) -> pd.DataFrame:
    import joblib
    from src.inference import preprocesar_mes
    return preprocesar_mes(cfg, df, joblib.load(os.path.join(ctx["ref_dir"], "referencia.pkl")))


with open(os.path.join(PROJECT_ROOT, "config", "config.yaml"), "r", encoding="utf-8") as _f:
    _airflow_cfg = yaml.safe_load(_f).get("airflow", {})

default_args = {
    "owner": "mlops-mcd402",
    "depends_on_past": False,
    "start_date": datetime(2026, 1, 1),
    "retries": _airflow_cfg.get("retries", 2),
    "retry_delay": timedelta(minutes=_airflow_cfg.get("retry_delay_minutes", 3)),
    "email_on_failure": False,
}


# ---------------------------------------------------------------------------
# Tareas
# ---------------------------------------------------------------------------

def t_preparar(**ctx) -> None:
    """Ubica la inferencia del mes, el champion que la hizo y su referencia."""
    from src.inference import cargar_campeon, construir_referencia, directorio_referencia
    from src.monitoreo import carpeta_inferencia, construir_referencia_monitoreo, numero_mes

    cfg = _cfg()
    mes = _mes(ctx, cfg)
    carpeta = carpeta_inferencia(cfg, mes)
    if carpeta is None:
        raise FileNotFoundError(f"No hay inferencia de {mes}: corre primero inferencia_venta_financiera.")
    with open(os.path.join(carpeta, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    version = str(meta["model_version"])
    campeon = cargar_campeon(cfg, version=version)
    resumen_ref = construir_referencia(cfg, campeon)
    ref_dir = directorio_referencia(cfg, version)
    construir_referencia_monitoreo(cfg, campeon, ref_dir, resumen_ref)

    rezago = int(cfg["monitoreo"]["rezago_target_meses"])
    n_medido = numero_mes(mes) - rezago
    mes_medido, carpeta_medido, nota = None, None, ""
    ref_dir_medido, modelo_medido = ref_dir, f"{meta['modelo_registrado']}_v{version}"
    carpeta_medido = carpeta_inferencia(cfg, f"p{n_medido}")
    if carpeta_medido is None:
        nota = f"No hay inferencia de p{n_medido} (referencia o sin puntuar): no hay performance que medir."
    else:
        # Nivel 2 con la referencia del modelo que puntuo ese mes (puede ser otro champion)
        with open(os.path.join(carpeta_medido, "meta.json"), "r", encoding="utf-8") as f:
            meta_med = json.load(f)
        v_med = str(meta_med["model_version"])
        if v_med != version:
            camp_med = cargar_campeon(cfg, version=v_med)
            res_med = construir_referencia(cfg, camp_med)
            ref_dir_medido = directorio_referencia(cfg, v_med)
            construir_referencia_monitoreo(cfg, camp_med, ref_dir_medido, res_med)
        else:
            res_med = resumen_ref
        modelo_medido = f"{meta_med['modelo_registrado']}_v{v_med}"
        if n_medido <= numero_mes(res_med["meses_referencia"][0]):
            nota = f"p{n_medido} es la referencia de v{v_med} o anterior: no hay performance de produccion."
            carpeta_medido = None
        else:
            mes_medido = f"p{n_medido}"

    contexto = {"mes": mes, "carpeta": carpeta, "meta": meta, "ref_dir": ref_dir,
                "modelo": f"{meta['modelo_registrado']}_v{version}",
                "algoritmo": meta.get("model_name"), "version": version,
                "mes_medido": mes_medido, "carpeta_medido": carpeta_medido, "nota_nivel2": nota,
                "ref_dir_medido": ref_dir_medido, "modelo_medido": modelo_medido}
    with open(os.path.join(_trabajo(cfg, mes), "contexto.json"), "w", encoding="utf-8") as f:
        json.dump(contexto, f, indent=2)
    print(f"[Monitoreo] {mes} | modelo {contexto['modelo']} ({contexto['algoritmo']}) | "
          f"nivel 2: {mes_medido or nota}")


def t_drift_variables(**ctx) -> None:
    from src.inference import cargar_mes
    from src.monitoreo import drift_variables
    cfg = _cfg()
    mes = _mes(ctx, cfg)
    c = _contexto(cfg, mes)
    df = cargar_mes(cfg, mes)["df"]
    filas = drift_variables(c, df, _preprocesar(cfg, c, df))
    _guardar(cfg, mes, "lvl1_variables", filas)
    print(f"[drift_variables] {len(filas)} indicadores")


def t_drift_score(**ctx) -> None:
    from src.drift import distribucion_por_cortes
    from src.monitoreo import carpeta_inferencia, drift_score, leer_historico, numero_mes
    cfg = _cfg()
    mes = _mes(ctx, cfg)
    c = _contexto(cfg, mes)
    col_id = cfg["inference"]["columna_id"]
    post = pd.read_csv(os.path.join(c["carpeta"], "scores_clientes.csv"))

    anterior = f"p{numero_mes(mes) - 1}"
    previo = None
    if anterior == c["ref"]["meses_referencia"][0]:
        ruta = os.path.join(c["ref_dir"], f"scores_{anterior}.csv")
        previo = {"scores": pd.read_csv(ruta), "dist": c["ref"]["score"]["dist"], "se_mantiene": None}
    else:
        carpeta_prev = carpeta_inferencia(cfg, anterior)
        if carpeta_prev:
            with open(os.path.join(carpeta_prev, "meta.json"), "r", encoding="utf-8") as f:
                if str(json.load(f)["model_version"]) != c["version"]:
                    carpeta_prev = None  # cambio de champion: la migracion se reinicia
                    print(f"[drift_score] {anterior} lo puntuo otra version: sin matriz de migracion este mes.")
        if carpeta_prev:
            sc = pd.read_csv(os.path.join(carpeta_prev, "scores_clientes.csv"), usecols=[col_id, "prob"])
            hist = leer_historico(cfg, 1)
            base = None
            if hist is not None:
                h = hist[(hist["fecha"] == anterior) & (hist["indicador"] == "pct_se_mantiene_bucket")]
                base = float(h["valor"].iloc[-1]) if len(h) and pd.notna(h["valor"].iloc[-1]) else None
            previo = {"scores": sc, "se_mantiene": base,
                      "dist": list(distribucion_por_cortes(sc["prob"], c["ref"]["score"]["cortes"]))}
    filas = drift_score(c, post, previo)
    _guardar(cfg, mes, "lvl1_score", filas)
    print(f"[drift_score] {len(filas)} indicadores | mes anterior: {anterior}")


def t_drift_grupos(**ctx) -> None:
    from src.monitoreo import drift_grupos
    cfg = _cfg()
    mes = _mes(ctx, cfg)
    c = _contexto(cfg, mes)
    post = pd.read_csv(os.path.join(c["carpeta"], "scores_clientes.csv"))
    _guardar(cfg, mes, "lvl1_grupos", drift_grupos(c, post))


def t_operativo(**ctx) -> None:
    from src.inference import cargar_mes
    from src.monitoreo import operativo
    cfg = _cfg()
    mes = _mes(ctx, cfg)
    c = _contexto(cfg, mes)
    ruta = os.path.join(c["carpeta"], "compute_logs.json")
    compute = json.load(open(ruta, encoding="utf-8")) if os.path.exists(ruta) else {}
    df = cargar_mes(cfg, mes)["df"]  # para el % de duplicados en la entrada
    _guardar(cfg, mes, "lvl1_operativo", operativo(c, c["meta"], compute, df))


def t_performance(**ctx) -> None:
    """Nivel 2 sobre el mes cuyo target ya llego (rezago)."""
    from src.drive import asegurar_mes
    from src.monitoreo import leer_historico, numero_mes, performance_y_negocio
    cfg = _cfg()
    mes = _mes(ctx, cfg)
    c = _contexto(cfg, mes, medido=True)
    if not c["mes_medido"]:
        _guardar(cfg, mes, "lvl2", [])
        print(f"[performance] {c['nota_nivel2']}")
        return
    objetivo = cfg.get("columna_objetivo", "target")
    raw = pd.read_csv(asegurar_mes(cfg, numero_mes(c["mes_medido"])))
    post = pd.read_csv(os.path.join(c["carpeta_medido"], "scores_clientes.csv"))
    if len(raw) != len(post):
        raise RuntimeError(f"{c['mes_medido']}: filas del mes ({len(raw)}) != clientes puntuados ({len(post)}).")
    y = raw[objetivo].astype(int).to_numpy()
    X = _preprocesar(cfg, c, raw.drop(columns=[objetivo]))
    filas = performance_y_negocio(c, c["mes_medido"], post, X, y, leer_historico(cfg, 2))
    _guardar(cfg, mes, "lvl2", filas)
    print(f"[performance] {c['mes_medido']}: {len(filas)} indicadores")


def t_consolidar(**ctx) -> None:
    """Archivos del contrato, historico, diagnostico cruzado y run de MLflow."""
    from src.inference import _iniciar_mlflow, enlazar_runs
    from src.monitoreo import (diagnostico_cruzado, directorio_monitoreo, guardar_historico,
                               leer_historico, peor_estado)
    cfg = _cfg()
    mes = _mes(ctx, cfg)
    c = _contexto(cfg, mes)
    trab = _trabajo(cfg, mes)
    salida = directorio_monitoreo(cfg, mes)

    lvl1 = pd.concat([pd.read_csv(os.path.join(trab, f"{n}.csv"))
                      for n in ("lvl1_variables", "lvl1_score", "lvl1_grupos", "lvl1_operativo")],
                     ignore_index=True)
    lvl2 = pd.read_csv(os.path.join(trab, "lvl2.csv"))
    ruta1 = os.path.join(salida, f"mon_lvl_1_{mes}.csv")
    lvl1.to_csv(ruta1, index=False)
    guardar_historico(cfg, 1, lvl1)
    ruta2 = None
    if len(lvl2):
        ruta2 = os.path.join(salida, f"mon_lvl_2_{c['mes_medido']}.csv")
        lvl2.to_csv(ruta2, index=False)
        guardar_historico(cfg, 2, lvl2)

    def _estado_dim(df, dims):
        sub = df[df["dimension"].isin(dims)]
        return peor_estado(sub["estado"].tolist())

    def _valor(df, ind):
        s = df[(df["indicador"] == ind) & (df["variable"].fillna("") == "")]["valor"]
        return float(s.iloc[0]) if len(s) and pd.notna(s.iloc[0]) else None

    # Diagnostico cruzado sobre el mes medido (drift de ese mes + su performance real)
    diag = None
    if len(lvl2):
        hist1 = leer_historico(cfg, 1)
        lvl1_medido = (hist1[(hist1["fecha"] == c["mes_medido"]) & (hist1["modelo"] == c["modelo_medido"])]
                       if hist1 is not None else lvl1.iloc[0:0])
        diag = diagnostico_cruzado(cfg, lvl1_medido, lvl2)
    alerta_temprana = diagnostico_cruzado(cfg, lvl1, lvl1.iloc[0:0])  # drift del mes actual, sin target aun

    reporte = {
        "mes": mes, "modelo": c["modelo"], "algoritmo": c["algoritmo"],
        "nivel_1": {"datos": _estado_dim(lvl1, ["datos_crudo", "datos_preprocesado"]),
                    "score": _estado_dim(lvl1, ["score"]), "migracion": _estado_dim(lvl1, ["migracion"]),
                    "grupos": _estado_dim(lvl1, ["grupos"]), "operativo": _estado_dim(lvl1, ["operativo"]),
                    "psi_score": _valor(lvl1, "psi_score"),
                    "psi_ponderado": _valor(lvl1, "psi_ponderado_importancia"),
                    "con_drift": alerta_temprana["con_drift"]},
        "nivel_2": None if not len(lvl2) else {
            "mes_medido": c["mes_medido"], "modelo_medido": c["modelo_medido"],
            "performance": _estado_dim(lvl2, ["performance"]), "negocio": _estado_dim(lvl2, ["negocio"]),
            "gini_pct": _valor(lvl2, "gini_pct"), "gini_caida_pts": _valor(lvl2, "gini_caida_pts"),
            "oe_global": _valor(lvl2, "oe_global"), "orden_grupos_pct": _valor(lvl2, "orden_grupos_pct")},
        "nota_nivel_2": c["nota_nivel2"],
        "diagnostico": diag,
        "rezago_target_meses": cfg["monitoreo"]["rezago_target_meses"],
    }
    with open(os.path.join(salida, f"diagnostico_{mes}.json"), "w", encoding="utf-8") as f:
        json.dump(reporte, f, indent=2, ensure_ascii=False)

    # MLflow: run de monitoreo enlazado al de inferencia
    mlflow = _iniciar_mlflow(cfg)
    with mlflow.start_run(run_name=f"monitoreo_{mes}_{c['meta']['corrida_inf']}") as run:
        tags = {"etapa": "monitoreo", "mes": mes, "modelo": c["modelo"], "algoritmo": str(c["algoritmo"]),
                "inference_run_id": c["meta"].get("inference_run_id", ""),
                "corrida_inf": c["meta"]["corrida_inf"], "airflow_dag_run_id": ctx["dag_run"].run_id,
                "con_drift": str(reporte["nivel_1"]["con_drift"])}
        if diag:
            tags.update({"mes_medido": c["mes_medido"], "diagnostico": diag["diagnostico"],
                         "caso_diagnostico": diag["caso"]})
        mlflow.set_tags(tags)
        metricas = {k: v for k, v in {"psi_score": reporte["nivel_1"]["psi_score"],
                                      "psi_ponderado": reporte["nivel_1"]["psi_ponderado"]}.items() if v is not None}
        if reporte["nivel_2"]:
            metricas.update({k: v for k, v in reporte["nivel_2"].items() if isinstance(v, (int, float))})
        mlflow.log_metrics(metricas)
        mlflow.log_artifact(ruta1, artifact_path="monitoreo")
        if ruta2:
            mlflow.log_artifact(ruta2, artifact_path="monitoreo")
        mlflow.log_artifact(os.path.join(salida, f"diagnostico_{mes}.json"), artifact_path="monitoreo")
        run_mon = run.info.run_id
    if c["meta"].get("inference_run_id"):
        enlazar_runs(cfg, c["meta"]["inference_run_id"], run_mon)

    shutil.rmtree(trab, ignore_errors=True)
    print(f"[Consolidar] {mes}: nivel 1 = {reporte['nivel_1']} | nivel 2 = {reporte['nivel_2']} | "
          f"diagnostico = {diag['diagnostico'] if diag else '—'}")
    return run_mon


def _challenger_pendiente(cfg: dict) -> dict | None:
    """Pendiente si existe la marca del gatillo o el alias @challenger en el Registry."""
    from src.monitoreo import ruta_pendiente
    ruta = ruta_pendiente(cfg)
    if os.path.exists(ruta):
        with open(ruta, "r", encoding="utf-8") as f:
            return json.load(f)
    try:
        from mlflow.tracking import MlflowClient
        from src.inference import _configurar_tracking
        _configurar_tracking(cfg)
        m = cfg.get("mlflow", {})
        mv = MlflowClient().get_model_version_by_alias(m.get("modelo_registrado"), m.get("alias_challenger", "challenger"))
        return {"mes": "registry", "version": mv.version}
    except Exception:
        return None


def t_evaluar_gatillo(**ctx) -> None:
    """Politica de gatillo del challenger (monitoreo.gatillo de config.yaml; D20)."""
    from mlflow.tracking import MlflowClient
    from src.inference import _iniciar_mlflow
    from src.monitoreo import directorio_monitoreo, evaluar_gatillo, historial_diagnosticos, ruta_pendiente
    cfg = _cfg()
    mes = _mes(ctx, cfg)
    with open(os.path.join(directorio_monitoreo(cfg, mes), f"diagnostico_{mes}.json"), "r", encoding="utf-8") as f:
        modelo = json.load(f)["modelo"]
    decision = evaluar_gatillo(cfg, mes, modelo, historial_diagnosticos(cfg, modelo), _challenger_pendiente(cfg))
    decision["fecha_evaluacion"] = datetime.now().isoformat(timespec="seconds")
    ruta = os.path.join(directorio_monitoreo(cfg, mes), f"gatillo_{mes}.json")
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(decision, f, indent=2, ensure_ascii=False)
    if decision["disparado"]:
        with open(ruta_pendiente(cfg), "w", encoding="utf-8") as f:
            json.dump({"mes": mes, "mes_medido": decision["mes_medido"], "modelo": modelo,
                       "regla": decision["regla"], "fecha": decision["fecha_evaluacion"]}, f, indent=2)

    # Trazabilidad en MLflow: en el mismo run del monitoreo del mes
    run_mon = ctx["ti"].xcom_pull(task_ids="consolidar")
    if run_mon:
        _iniciar_mlflow(cfg)
        cli = MlflowClient()
        cli.set_tag(run_mon, "gatillo_disparado", str(decision["disparado"]))
        cli.set_tag(run_mon, "gatillo_regla", str(decision["regla"]))
        cli.set_tag(run_mon, "gatillo_bloqueado", str(decision["bloqueado"]))
        cli.set_tag(run_mon, "gatillo_motivo", decision["motivo"][:4900])
        cli.log_artifact(run_mon, ruta, artifact_path="monitoreo")
    print(f"[Gatillo] {mes}: disparado={decision['disparado']} | {decision['motivo']}")
    ctx["ti"].xcom_push(key="disparado", value=bool(decision["disparado"]))
    ctx["ti"].xcom_push(key="mes_medido", value=decision["mes_medido"])


def t_generar_tablero(**ctx) -> None:
    """Fase 7: regenera reports/index.html con los resultados del monitoreo (solo agregados)."""
    from src.tablero import generar_tablero
    generar_tablero(_cfg())


# ---------------------------------------------------------------------------
# Definicion del DAG
# ---------------------------------------------------------------------------

with DAG(
    dag_id="monitoreo_venta_financiera",
    default_args=default_args,
    description="Proyecto Final: monitoreo nivel 1 (data/score drift, operativo) y nivel 2 (concept drift, negocio)",
    schedule=None,
    catchup=False,
    tags=["mlops", "mcd402", "monitoreo", "proyecto-final"],
) as dag:

    preparar = PythonOperator(task_id="preparar", python_callable=t_preparar)
    etapas = [
        PythonOperator(task_id="drift_variables", python_callable=t_drift_variables),
        PythonOperator(task_id="drift_score", python_callable=t_drift_score),
        PythonOperator(task_id="drift_grupos", python_callable=t_drift_grupos),
        PythonOperator(task_id="operativo", python_callable=t_operativo),
        PythonOperator(task_id="performance", python_callable=t_performance),
    ]
    consolidar = PythonOperator(task_id="consolidar", python_callable=t_consolidar)
    gatillo = PythonOperator(task_id="evaluar_gatillo", python_callable=t_evaluar_gatillo)
    hay_gatillo = ShortCircuitOperator(
        task_id="hay_gatillo",
        python_callable=lambda **c: bool(c["ti"].xcom_pull(task_ids="evaluar_gatillo", key="disparado")),
    )
    # Fase 5: entrenamiento continuo del challenger (no espera: el monitoreo termina aqui)
    disparar_challenger = TriggerDagRunOperator(
        task_id="disparar_challenger",
        trigger_dag_id="automl_venta_financiera",
        conf={"modo": "challenger",
              "mes_comparacion": "{{ ti.xcom_pull(task_ids='evaluar_gatillo', key='mes_medido') }}",
              "origen_gatillo": "{{ dag_run.conf.get('mes', '') }}"},
        wait_for_completion=False,
    )

    # Fase 7: el tablero se regenera con cada monitoreo (enunciado 4.5: "generado por el pipeline")
    tablero = PythonOperator(task_id="generar_tablero", python_callable=t_generar_tablero, retries=0)

    preparar >> etapas >> consolidar >> gatillo >> hay_gatillo >> disparar_challenger
    gatillo >> tablero
