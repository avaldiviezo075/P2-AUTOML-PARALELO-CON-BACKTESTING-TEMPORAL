"""Entrenamiento de modelos del sistema AutoML.

Define el catalogo de modelos (3 base + 6 adicionales), los entrena
(secuencial o paralelo segun config), aplica HPO, calcula metricas,
ejecuta backtesting temporal, selecciona el campeon usando GetBestModel
y guarda los artefactos de la corrida.

Modelos base del curso: XGBoost, LightGBM, CatBoost.
Modelos adicionales: LDA, Naive Bayes Gaussiano, MLP, Arbol de Decision,
KNN ponderado, SVM lineal.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List

import catboost
import lightgbm
import xgboost
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from src.backtesting import ejecutar_backtesting
from src.evaluation import calcular_auc, GetBestModel
from src.hpo import ejecutar_hpo
from src.parallelism import entrenar_paralelo
from src.registry import (
    crear_directorio_corrida,
    guardar_metadata,
    guardar_modelo,
    guardar_resumen,
)

# Mapa de nombre -> clase para instanciar copia fresca en backtesting
CLASES_MODELOS: Dict[str, Any] = {}


def construir_modelos(seed: int) -> Dict[str, Dict[str, Any]]:
    """Construye el catalogo de modelos con sus hiperparametros iniciales.

    Args:
        seed: Semilla aleatoria aplicada a los modelos que lo soportan.

    Returns:
        Diccionario {nombre: {"modelo": estimador, "hiperparametros": dict}}.
    """
    global CLASES_MODELOS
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
        # --- Modelos adicionales ---
        "lda": {
            "modelo": LinearDiscriminantAnalysis(),
            "hiperparametros": {},
        },
        "naive_bayes_gaussiano": {
            "modelo": GaussianNB(),
            "hiperparametros": {},
        },
        "mlp": {
            "modelo": MLPClassifier(
                hidden_layer_sizes=(64, 32),
                max_iter=300,
                early_stopping=True,
                random_state=seed,
            ),
            "hiperparametros": {"hidden_layer_sizes": [64, 32], "max_iter": 300},
        },
        "arbol_decision": {
            "modelo": DecisionTreeClassifier(random_state=seed, max_depth=8),
            "hiperparametros": {"max_depth": 8},
        },
        "knn_ponderado": {
            "modelo": KNeighborsClassifier(weights="distance", n_neighbors=7),
            "hiperparametros": {"weights": "distance", "n_neighbors": 7},
        },
        "svm_lineal": {
            "modelo": LinearSVC(random_state=seed, max_iter=5000),
            "hiperparametros": {"max_iter": 5000},
        },
    }
    CLASES_MODELOS = {nombre: type(entrada["modelo"]) for nombre, entrada in catalogo.items()}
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
        })

    return resultados


def _registrar_artefactos_en(
    directorio: str,
    config: Dict[str, Any],
    campeon: Dict[str, Any],
    resultados: list,
    bloque_parallelism: Dict[str, Any] | None = None,
    bloque_backtesting: Dict[str, Any] | None = None,
) -> str:
    """Guarda modelos, metadata extendida y resumen en un directorio ya creado.

    Args:
        directorio: Directorio de corrida ya existente.
        config: Configuracion del sistema.
        campeon: Modelo campeon seleccionado (puede ser None).
        resultados: Lista de resultados de todos los modelos entrenados.
        bloque_parallelism: Metricas de paralelismo (o None).
        bloque_backtesting: Resultados de backtesting (o None).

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
        if registro["nombre"] == nombre_campeon and "umbral_optimo" in registro:
            performance["umbral_decision_optimo"] = round(registro["umbral_optimo"]["umbral"], 4)
            performance["f1_en_umbral_optimo"] = round(registro["umbral_optimo"]["f1"], 4)
            performance["tipo_score_umbral"] = registro["umbral_optimo"].get("tipo_score", "probabilidad")

        guardar_metadata(
            nombre=registro["nombre"],
            performance=performance,
            hiperparametros=registro["hiperparametros"],
            directorio=directorio,
            hpo=registro.get("hpo"),
            parallelism=bloque_parallelism,
            backtesting=bloque_backtesting if registro["nombre"] == nombre_campeon else None,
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
        bloque_backtesting: Resultados de backtesting (o None).

    Returns:
        Ruta del directorio de corrida creado.
    """
    directorio = crear_directorio_corrida(config.get("output_dir", "data/output"))
    return _registrar_artefactos_en(
        directorio, config, campeon, resultados, bloque_parallelism, bloque_backtesting
    )


def ejecutar_entrenamiento(datos: Dict[str, Any], config: Dict[str, Any]) -> Dict[str, Any]:
    """Orquesta el entrenamiento completo, HPO, paralelismo y backtesting.

    Args:
        datos: Salida de preprocessing (X_train, X_test, y_train, y_test, etc).
        config: Configuracion leida desde config.yaml.

    Returns:
        Diccionario con campeon, resultados, directorio y bloques de metadata.
    """
    print("=" * 60)
    print("  ENTRENAMIENTO")
    print("=" * 60)

    seed = config.get("random_seed", 42)
    usar_paralelo = config.get("parallel", False)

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

    print("\n" + "=" * 60)
    print("  SELECCION PRELIMINAR DEL CAMPEON (GetBestModel)")
    print("=" * 60)

    campeon_preliminar = GetBestModel(
        resultados,
        X_test=datos["X_test"],
        y_test=datos["y_test"],
        max_decay_percent=config.get("max_decay_percent", 10.0),
        min_auc_test=config.get("min_auc_test", 0.55),
    )

    # Crear directorio de corrida ANTES del backtesting para escribir ahi directamente
    directorio = crear_directorio_corrida(config.get("output_dir", "data/output"))

    # Backtesting sobre el campeon preliminar
    bloque_backtesting = None
    if campeon_preliminar is not None:
        clase_campeon = CLASES_MODELOS.get(campeon_preliminar["nombre"], type(campeon_preliminar["modelo"]))
        bloque_backtesting = ejecutar_backtesting(
            modelo=campeon_preliminar["modelo"],
            tipo_modelo=clase_campeon,
            input_dir=config.get("input_dir", "data/input"),
            directorio_corrida=directorio,
            config=config,
        )

    # Revalidar campeon con estabilidad de backtesting
    print("\n" + "=" * 60)
    print("  SELECCION FINAL DEL CAMPEON (con backtesting)")
    print("=" * 60)

    campeon = GetBestModel(
        resultados,
        X_test=datos["X_test"],
        y_test=datos["y_test"],
        max_decay_percent=config.get("max_decay_percent", 10.0),
        min_auc_test=config.get("min_auc_test", 0.55),
        bloque_backtesting=bloque_backtesting,
        drift_alert_threshold=config.get("drift_alert_threshold", 5.0),
    )

    if campeon is None:
        print("  Ningun modelo cumplio los criterios de seleccion.")
    else:
        print(f"  Modelo campeon: {campeon['nombre']}")
        print(f"  AUC Test: {campeon['auc_test']:.4f}")
        print(f"  Decay: {campeon['decay_percent']:.2f}%")
        print(f"  Umbral optimo (F1): {campeon['umbral_optimo']['umbral']:.4f} "
              f"(F1={campeon['umbral_optimo']['f1']:.4f})")

    directorio = _registrar_artefactos_en(
        directorio, config, campeon, resultados, bloque_parallelism, bloque_backtesting
    )

    return {
        "campeon": campeon,
        "resultados": resultados,
        "directorio": directorio,
        "parallelism": bloque_parallelism,
        "backtesting": bloque_backtesting,
    }
