"""Entrenamiento de modelos del sistema AutoML.

Define el catalogo de modelos (3 base + 6 adicionales), los entrena
(secuencial o paralelo segun config), aplica HPO, calcula metricas,
ejecuta backtesting temporal sobre cada candidato P1, selecciona el
campeon usando GetBestModel y guarda los artefactos de la corrida.

Modelos base del curso: XGBoost, LightGBM, CatBoost.
Modelos adicionales (Proyecto Final): Arbol de Decision, Random Forest, Extra Trees,
AdaBoost, Gradient Boosting y HistGradientBoosting de scikit-learn.

Proyecto Final: en el avance (2026-12-05) el profesor recomendo "un modelo de los arboles
de decisiones o de los boosting" en lugar de los parametricos. Los 6 adicionales de la P1
(LDA, Naive Bayes, MLP, KNN y SVM lineal; el arbol se mantiene) se reemplazan por
ensambles de arboles. Se siguen entrenando 9 modelos (3 base + 6 adicionales, P1).
"""

from __future__ import annotations

import time
from typing import Any, Dict, List

import catboost
import lightgbm
import xgboost
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.tree import DecisionTreeClassifier

from src.backtesting import ejecutar_backtesting, ejecutar_backtesting_modelo
from src.evaluation import calcular_auc, calcular_decay, GetBestModel
from src.hpo import ejecutar_hpo
from src.monitoring import registrar_log_modelo, guardar_compute_logs
from src.parallelism import entrenar_paralelo
from src.registry import (
    configurar_mlflow,
    crear_directorio_corrida,
    guardar_metadata,
    guardar_modelo,
    guardar_resumen,
    promover_campeon,
)


def construir_modelos(seed: int) -> Dict[str, Dict[str, Any]]:
    """Construye el catalogo de modelos con sus hiperparametros iniciales.

    Args:
        seed: Semilla aleatoria aplicada a los modelos que lo soportan.

    Returns:
        Diccionario {nombre: {"modelo": estimador, "hiperparametros": dict}}.
    """
    catalogo = {
        # --- Modelos base del curso ---
        "xgb": {
            "modelo": xgboost.XGBClassifier(eval_metric="logloss", random_state=seed, n_jobs=-1),
            "hiperparametros": {"eval_metric": "logloss"},
        },
        "lgbm": {
            "modelo": lightgbm.LGBMClassifier(random_state=seed, n_jobs=-1, verbose=-1),
            "hiperparametros": {"verbose": -1},
        },
        "catb": {
            "modelo": catboost.CatBoostClassifier(verbose=0, random_state=seed),
            "hiperparametros": {"verbose": 0},
        },
        # --- Modelos adicionales: arboles y ensambles de arboles (Proyecto Final) ---
        "arbol_decision": {
            "modelo": DecisionTreeClassifier(random_state=seed, max_depth=8),
            "hiperparametros": {"max_depth": 8},
        },
        "random_forest": {
            "modelo": RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=50,
                                             random_state=seed, n_jobs=-1),
            "hiperparametros": {"n_estimators": 200, "max_depth": 10, "min_samples_leaf": 50},
        },
        "extra_trees": {
            "modelo": ExtraTreesClassifier(n_estimators=200, max_depth=10, min_samples_leaf=50,
                                           random_state=seed, n_jobs=-1),
            "hiperparametros": {"n_estimators": 200, "max_depth": 10, "min_samples_leaf": 50},
        },
        "adaboost": {
            "modelo": AdaBoostClassifier(n_estimators=100, learning_rate=0.5, random_state=seed),
            "hiperparametros": {"n_estimators": 100, "learning_rate": 0.5},
        },
        "gradient_boosting": {
            "modelo": GradientBoostingClassifier(n_estimators=100, max_depth=3, subsample=0.8,
                                                 random_state=seed),
            "hiperparametros": {"n_estimators": 100, "max_depth": 3, "subsample": 0.8},
        },
        "hist_gradient_boosting": {
            "modelo": HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1,
                                                     max_leaf_nodes=31, random_state=seed),
            "hiperparametros": {"max_iter": 200, "learning_rate": 0.1, "max_leaf_nodes": 31},
        },
    }
    return catalogo


def entrenar_y_evaluar(
    catalogos: Dict[str, Dict[str, Any]],
    X_train: Any,
    y_train: Any,
    X_test: Any,
    y_test: Any,
) -> List[Dict[str, Any]]:
    """Entrena cada modelo del catalogo en modo secuencial y calcula metricas.

    Args:
        catalogos: Catalogo de modelos de construir_modelos().
        X_train, y_train: Conjunto de entrenamiento.
        X_test, y_test: Conjunto de test.

    Returns:
        Lista de diccionarios con modelo, metricas y el propio estimador.
    """
    resultados = []
    total = len(catalogos)

    for indice, (nombre, entrada) in enumerate(catalogos.items(), start=1):
        modelo = entrada["modelo"]
        print(f"\n[{indice}/{total}] Entrenando: {nombre}")
        inicio = time.time()
        try:
            modelo.fit(X_train, y_train)
        except Exception as error:
            print(f"  [ERROR] {nombre} fallo: {error}. Se omite.")
            continue
        tiempo = time.time() - inicio

        auc_train = calcular_auc(modelo, X_train, y_train)
        auc_test = calcular_auc(modelo, X_test, y_test)
        print(f"  AUC Train: {auc_train:.4f} | AUC Test: {auc_test:.4f} | Tiempo: {tiempo:.2f}s")

        hiperparametros_reales = modelo.get_params() if hasattr(modelo, "get_params") else entrada["hiperparametros"]

        resultados.append({
            "nombre": nombre,
            "modelo": modelo,
            "hiperparametros": hiperparametros_reales,
            "auc_train": auc_train,
            "auc_test": auc_test,
            "tiempo_seg": tiempo,
            "hpo": entrada.get("hpo"),
            "_tiempo_seg_raw": tiempo,
        })

    return resultados


def _ejecutar_backtesting_candidatos(
    resultados: List[Dict[str, Any]],
    max_decay_percent: float,
    min_auc_test: float,
    input_dir: str,
    config: Dict[str, Any],
    datos: Dict[str, Any] | None = None,
) -> None:
    """Evalua cada candidato P1 sobre particiones futuras sin reentrenar.

    Parcial P3: usa el modelo ya entrenado y las transformaciones del
    preprocesamiento original (encoders y scaler de 'datos') para evaluar
    cada particion posterior al cutoff sin hacer fit.

    Solo se ejecuta sobre los modelos que pasan el filtro de la P1
    (decay <= max_decay_percent y auc_test >= min_auc_test). El bloque
    'bloque_backtesting' se agrega in-place a cada registro candidato.

    Args:
        resultados: Lista de resultados de entrenamiento (se modifica in-place).
        max_decay_percent: Umbral maximo de decay para ser candidato.
        min_auc_test: AUC minimo en test para ser candidato.
        input_dir: Directorio con las particiones CSV.
        config: Configuracion del sistema.
        datos: Salida de preprocessing con encoders, escalador y features.
    """
    print("\n" + "=" * 60)
    print("  BACKTESTING TEMPORAL — candidatos P1 (sin reentrenamiento)")
    print("=" * 60)

    encoders = (datos or {}).get("encoders", {})
    escalador = (datos or {}).get("escalador", None)
    features  = (datos or {}).get("features", [])

    candidatos = [
        r for r in resultados
        if calcular_decay(r["auc_train"], r["auc_test"]) <= max_decay_percent
        and r["auc_test"] >= min_auc_test
    ]

    print(f"[Backtesting] {len(candidatos)} candidatos pasan el filtro P1.")

    for registro in candidatos:
        nombre = registro["nombre"]
        print(f"\n[Backtesting] Modelo: {nombre}")
        try:
            bloque = ejecutar_backtesting_modelo(
                modelo=registro["modelo"],
                nombre_modelo=nombre,
                input_dir=input_dir,
                config=config,
                encoders=encoders,
                escalador=escalador,
                features=features,
                auc_train_original=registro["auc_train"],
            )
            registro["bloque_backtesting"] = bloque
        except Exception as e:
            print(f"  [Backtesting] {nombre} fallo: {e}. Se omite backtesting.")
            registro["bloque_backtesting"] = None


def _registrar_artefactos_en(
    directorio: str,
    config: Dict[str, Any],
    campeon: Dict[str, Any],
    resultados: list,
    bloque_parallelism: Dict[str, Any] | None = None,
    bloque_backtesting: Dict[str, Any] | None = None,
) -> str:
    """Guarda modelos, metadata extendida y resumen en un directorio ya creado.

    El bloque 'backtesting' se incluye en el JSON de cada modelo que
    tenga su propio bloque_backtesting (candidatos P1). El bloque del
    campeon tambien se guarda en backtesting_results.json (§8.4).

    Args:
        directorio: Directorio de corrida ya existente.
        config: Configuracion del sistema.
        campeon: Modelo campeon seleccionado (puede ser None).
        resultados: Lista de resultados de todos los modelos entrenados.
        bloque_parallelism: Metricas de paralelismo (o None).
        bloque_backtesting: Bloque del campeon para backtesting_results.json.

    Returns:
        Ruta del directorio de corrida.
    """
    nombre_campeon = campeon["nombre"] if campeon else None

    for registro in resultados:
        guardar_modelo(registro["modelo"], registro["nombre"], directorio)

        performance = {
            "auc_train": round(registro["auc_train"], 4),
            "auc_test": round(registro["auc_test"], 4),
            "decay_percent": round(registro.get("decay_percent", 0.0), 4),
            "training_time_segs": round(registro["tiempo_seg"], 4),
        }
        if registro["nombre"] == nombre_campeon and campeon:
            if "umbral_optimo" in campeon:
                performance["umbral_decision_optimo"] = round(campeon["umbral_optimo"]["umbral"], 4)
                performance["f1_en_umbral_optimo"] = round(campeon["umbral_optimo"]["f1"], 4)
                performance["tipo_score_umbral"] = campeon["umbral_optimo"].get("tipo_score", "probabilidad")
            if campeon.get("razon_cambio_campeon"):
                performance["razon_cambio_campeon"] = campeon["razon_cambio_campeon"]

        # Bloque backtesting: el propio del modelo si existe, sino None
        bt_modelo = registro.get("bloque_backtesting")

        guardar_metadata(
            nombre=registro["nombre"],
            performance=performance,
            hiperparametros=registro["hiperparametros"],
            directorio=directorio,
            hpo=registro.get("hpo"),
            parallelism=bloque_parallelism,
            backtesting=bt_modelo,
            config=config,
        )

    guardar_resumen(
        directorio, campeon, resultados, bloque_parallelism, bloque_backtesting
    )
    print(f"\nArtefactos guardados en: {directorio}")
    return directorio


def registrar_artefactos(
    config: Dict[str, Any], campeon: Dict[str, Any], resultados: list,
    bloque_parallelism: Dict[str, Any] | None = None,
    bloque_backtesting: Dict[str, Any] | None = None,
) -> str:
    """Crea el directorio de corrida y delega en _registrar_artefactos_en.

    Args:
        config: Configuracion del sistema.
        campeon: Modelo campeon seleccionado (puede ser None).
        resultados: Lista de resultados de todos los modelos entrenados.
        bloque_parallelism: Metricas de paralelismo (o None).
        bloque_backtesting: Resultados de backtesting del campeon (o None).

    Returns:
        Ruta del directorio de corrida creado.
    """
    directorio = crear_directorio_corrida(config.get("output_dir", "data/output"))
    return _registrar_artefactos_en(
        directorio, config, campeon, resultados, bloque_parallelism, bloque_backtesting
    )


def ejecutar_entrenamiento(datos: Dict[str, Any], config: Dict[str, Any]) -> Dict[str, Any]:
    """Orquesta el entrenamiento completo, HPO, paralelismo y backtesting.

    Flujo (§8 de la P2):
      1. HPO sobre los modelos configurados.
      2. Entrenamiento paralelo o secuencial de todos los modelos.
      3. Backtesting expanding walk-forward sobre cada candidato P1.
      4. GetBestModel: filtro de decay y mayor avg_auc_backtest (D8 actualizada).
      5. Guardar artefactos y resumen final con alertas en consola.

    Args:
        datos: Salida de preprocessing (X_train, X_test, y_train, y_test, etc).
        config: Configuracion leida desde config.yaml.

    Returns:
        Diccionario con campeon, resultados, directorio y bloques de metadata.
    """
    print("=" * 60)
    print("  ENTRENAMIENTO")
    print("=" * 60)

    configurar_mlflow(config)

    seed = config.get("random_seed", 42)
    usar_paralelo = config.get("parallel", False)
    max_decay = config.get("max_decay_percent", 10.0)
    min_auc = config.get("min_auc_test", 0.55)
    input_dir = config.get("input_dir", "data/input")

    catalogos = construir_modelos(seed)

    # HPO antes del entrenamiento definitivo
    catalogos = ejecutar_hpo(catalogos, datos["X_train"], datos["y_train"], config)

    bloque_parallelism = None

    if usar_paralelo:
        print("\n[Training] Modo PARALELO activado.")
        resultados, bloque_parallelism = entrenar_paralelo(
            catalogos,
            datos["X_train"],
            datos["y_train"],
            datos["X_test"],
            datos["y_test"],
            config,
        )
    else:
        print("\n[Training] Modo SECUENCIAL.")
        resultados = entrenar_y_evaluar(
            catalogos,
            datos["X_train"],
            datos["y_train"],
            datos["X_test"],
            datos["y_test"],
        )

    # Crear directorio de corrida ANTES del backtesting
    directorio = crear_directorio_corrida(config.get("output_dir", "data/output"))

    # Backtesting sobre cada candidato P1 sin reentrenar (Parcial P3 §3, §6.1)
    _ejecutar_backtesting_candidatos(
        resultados, max_decay, min_auc, input_dir, config, datos
    )

    # Seleccion final del campeon con criterio §7
    print("\n" + "=" * 60)
    print("  SELECCION FINAL DEL CAMPEON (GetBestModel §7)")
    print("=" * 60)

    campeon = GetBestModel(
        resultados,
        X_test=datos["X_test"],
        y_test=datos["y_test"],
        max_decay_percent=max_decay,
        min_auc_test=min_auc,
        drift_alert_threshold=config.get("drift_alert_threshold", 5.0),
        config=config,
    )

    # Guardar backtesting_results.json del campeon (§8.4)
    bloque_backtesting = None
    if campeon is not None:
        bloque_backtesting = campeon.get("bloque_backtesting")
        if bloque_backtesting:
            import json, os
            ruta_json = os.path.join(directorio, "backtesting_results.json")
            with open(ruta_json, "w", encoding="utf-8") as f:
                json.dump(bloque_backtesting, f, indent=4)

    if campeon is None:
        print("  Ningun modelo cumplio los criterios de seleccion.")
    else:
        print(f"  Modelo campeon: {campeon['nombre']}")
        print(f"  AUC Test: {campeon['auc_test']:.4f}")
        print(f"  Decay: {campeon['decay_percent']:.2f}%")
        bt = campeon.get("bloque_backtesting")
        if bt:
            print(f"  AUC promedio olas: {bt.get('avg_auc_backtest', 'N/A')}")
            print(f"  Decay promedio olas: {bt.get('avg_decay_pct', 'N/A')}%")
        print(
            f"  Umbral optimo (F1): {campeon['umbral_optimo']['umbral']:.4f} "
            f"(F1={campeon['umbral_optimo']['f1']:.4f})"
        )

    # Resumen final con alertas de drift en consola (§5.4)
    print("\n" + "=" * 60)
    print("  RESUMEN FINAL — ALERTAS DE DRIFT")
    print("=" * 60)
    alertas_globales = []
    for r in resultados:
        bt = r.get("bloque_backtesting")
        if bt and bt.get("drift_alert"):
            alertas_globales.append(
                f"  {r['nombre']}: olas con alerta = {bt.get('olas_con_alerta', [])}"
            )
    if alertas_globales:
        print("⚠ Modelos con alerta de drift en backtesting:")
        for msg in alertas_globales:
            print(msg)
    else:
        print("Sin alertas de drift en ningun candidato.")

    directorio = _registrar_artefactos_en(
        directorio, config, campeon, resultados, bloque_parallelism, bloque_backtesting
    )

    # Generar compute_logs.json (Seccion 9 del parcial)
    logs_modelos = [
        registrar_log_modelo(r["nombre"], r["tiempo_seg"], directorio)
        for r in resultados
    ]
    guardar_compute_logs(directorio, logs_modelos)

    # Punto extra: promover campeon al Model Registry
    if campeon is not None:
        promover_campeon(campeon, datos, config, directorio)

    return {
        "campeon": campeon,
        "resultados": resultados,
        "directorio": directorio,
        "parallelism": bloque_parallelism,
        "backtesting": bloque_backtesting,
    }
