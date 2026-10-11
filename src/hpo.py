"""Optimizacion de Hiperparametros (HPO) para el sistema AutoML.

Parcial P3: reemplaza RandomizedSearchCV por Optuna (libreria del mercado).
El contrato de salida de optimizar_modelo() y ejecutar_hpo() es identico
al de la P2 para que training.py no requiera cambios.

Estrategia (D5): Optuna con sampler TPE (Tree-structured Parzen Estimator),
que aprende de trials anteriores para explorar zonas prometedoras del espacio
de busqueda, a diferencia del muestreo aleatorio uniforme de RandomizedSearchCV.
Se integra con MLflow via MLflowCallback para que cada trial quede registrado.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import yaml
import optuna
from sklearn.model_selection import cross_val_score

# Silenciar logs verbosos de Optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)


def _cargar_espacios(ruta_yaml: str) -> Dict[str, Any]:
    """Carga los espacios de busqueda desde hpo_spaces.yaml.

    Args:
        ruta_yaml: Ruta al archivo de espacios de busqueda.

    Returns:
        Diccionario {nombre_modelo: espacio_de_busqueda}.
    """
    with open(ruta_yaml, "r", encoding="utf-8") as f:
        espacios = yaml.safe_load(f)

    def _normalizar(espacio: Dict) -> Dict:
        return {
            k: [None if v == "null" or v is None else v for v in vals]
            for k, vals in espacio.items()
        }
    return {nombre: _normalizar(esp) for nombre, esp in espacios.items()}


def _construir_objective(modelo_base: Any, espacio: Dict[str, Any],
                         X_train: Any, y_train: Any,
                         cv_folds: int, seed: int):
    """Retorna la funcion objetivo que Optuna minimiza (negativo del AUC CV).

    Optuna sugiere hiperparametros segun el tipo de cada valor en el espacio:
    - Lista de numeros flotantes  → suggest_float con los extremos del rango
    - Lista de enteros            → suggest_int con los extremos del rango
    - Lista con strings o mixta   → suggest_categorical

    Args:
        modelo_base: Estimador sklearn clonado en cada trial.
        espacio: Diccionario {parametro: lista_de_valores} del hpo_spaces.yaml.
        X_train: Matriz de entrenamiento.
        y_train: Vector objetivo.
        cv_folds: Numero de folds de validacion cruzada.
        seed: Semilla aleatoria.

    Returns:
        Funcion objective(trial) compatible con optuna.Study.optimize().
    """
    from sklearn.base import clone

    def objective(trial: optuna.Trial) -> float:
        params = {}
        for param, valores in espacio.items():
            valores_no_none = [v for v in valores if v is not None]
            tiene_none = None in valores

            # Decidir tipo de sugerencia segun los valores del espacio
            if all(isinstance(v, bool) for v in valores_no_none) or \
               any(isinstance(v, str) for v in valores_no_none) or \
               tiene_none:
                params[param] = trial.suggest_categorical(param, valores)
            elif all(isinstance(v, int) for v in valores_no_none):
                params[param] = trial.suggest_int(
                    param, min(valores_no_none), max(valores_no_none)
                )
            elif all(isinstance(v, (int, float)) for v in valores_no_none):
                params[param] = trial.suggest_float(
                    param, float(min(valores_no_none)), float(max(valores_no_none))
                )
            else:
                params[param] = trial.suggest_categorical(param, valores)

        modelo = clone(modelo_base)
        if "n_jobs" in modelo.get_params():
            params["n_jobs"] = 1
        modelo.set_params(**params)

        scores = cross_val_score(
            modelo, X_train, y_train,
            cv=cv_folds, scoring="roc_auc", n_jobs=1
        )
        return float(np.mean(scores))

    return objective


def optimizar_modelo(
    nombre: str,
    modelo: Any,
    X_train: Any,
    y_train: Any,
    espacio: Dict[str, Any],
    n_iter: int,
    cv_folds: int,
    seed: int,
    n_jobs: int = -1,
) -> Dict[str, Any] | None:
    """Ejecuta HPO con Optuna (TPE) sobre un modelo y retorna resultados.

    Contrato de salida identico a la P2: retorna un diccionario con
    'mejor_modelo', 'best_params' y bloque 'hpo', o None si falla.

    Args:
        nombre: Nombre del modelo.
        modelo: Estimador base sin optimizar.
        X_train: Matriz de entrenamiento.
        y_train: Vector objetivo.
        espacio: Espacio de hiperparametros del hpo_spaces.yaml.
        n_iter: Numero de trials de Optuna.
        cv_folds: Numero de folds de validacion cruzada.
        seed: Semilla aleatoria.
        n_jobs: No usado en Optuna (se mantiene por compatibilidad de firma).

    Returns:
        Diccionario con 'mejor_modelo', 'best_params' y bloque 'hpo',
        o None si la optimizacion fallo.
    """
    from sklearn.base import clone

    print(f"  [HPO-Optuna] {nombre}: TPE sampler ({n_iter} trials, {cv_folds} folds)...")
    inicio = time.time()

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    # Callback de MLflow: registra cada trial si MLflow esta activo
    callbacks = []
    try:
        from optuna.integration.mlflow import MLflowCallback
        import mlflow
        if mlflow.get_tracking_uri():
            mlflow_cb = MLflowCallback(
                tracking_uri=mlflow.get_tracking_uri(),
                metric_name="auc_cv",
                create_experiment=False,
                mlflow_kwargs={"run_name": f"hpo_{nombre}"},
            )
            callbacks.append(mlflow_cb)
    except Exception:
        pass  # MLflow no disponible o no configurado: continuar sin callback

    objective = _construir_objective(modelo, espacio, X_train, y_train, cv_folds, seed)

    try:
        study.optimize(objective, n_trials=n_iter, callbacks=callbacks, show_progress_bar=False)
    except Exception as error:
        print(f"  [HPO-Optuna] {nombre} fallo ({type(error).__name__}: {error}). Se omite.")
        return None

    tiempo = time.time() - inicio
    mejor_params = study.best_params
    mejor_score = study.best_value

    print(f"  [HPO-Optuna] {nombre}: mejor AUC CV = {mejor_score:.4f} ({tiempo:.1f}s)")

    # Reentrenar el mejor estimador sobre todo X_train con los mejores params
    mejor_modelo = clone(modelo)
    mejor_modelo.set_params(**mejor_params)
    if "n_jobs" in mejor_modelo.get_params():
        mejor_modelo.set_params(n_jobs=-1)
    mejor_modelo.fit(X_train, y_train)

    return {
        "mejor_modelo": mejor_modelo,
        "best_params":  mejor_params,
        "hpo": {
            "strategy":       "optuna_tpe",
            "n_trials":       n_iter,
            "best_params":    mejor_params,
            "best_cv_score":  round(float(mejor_score), 4),
            "time_s":         round(tiempo, 2),
        },
    }


def ejecutar_hpo(
    catalogo: Dict[str, Dict[str, Any]],
    X_train: Any,
    y_train: Any,
    config: Dict[str, Any],
) -> Dict[str, Dict[str, Any]]:
    """Orquesta la HPO con Optuna para todos los modelos configurados.

    Solo optimiza los modelos listados en config['hpo']['modelos'].
    Los demas modelos pasan sin cambios. Firma identica a la P2.

    Args:
        catalogo: Diccionario de modelos de construir_modelos().
        X_train: Matriz de entrenamiento.
        y_train: Vector objetivo.
        config: Configuracion del sistema (incluye bloque 'hpo').

    Returns:
        Catalogo actualizado con los mejores estimadores y bloques 'hpo'.
    """
    hpo_cfg = config.get("hpo", {})
    modelos_a_optimizar = hpo_cfg.get("modelos", [])
    n_iter = hpo_cfg.get("n_iter", 20)
    cv_folds = hpo_cfg.get("cv_folds", 3)
    seed = config.get("random_seed", 42)

    ruta_espacios = Path(config.get("hpo_spaces_path", "config/hpo_spaces.yaml"))
    if not ruta_espacios.exists():
        print("[HPO] hpo_spaces.yaml no encontrado. Se omite HPO.")
        return catalogo

    espacios = _cargar_espacios(str(ruta_espacios))

    print("\n" + "=" * 60)
    print("  HPO — Optimizacion con Optuna (TPE sampler)")
    print("=" * 60)

    for nombre in modelos_a_optimizar:
        if nombre not in catalogo:
            print(f"  [HPO] Modelo '{nombre}' no encontrado en catalogo. Se omite.")
            continue
        if nombre not in espacios:
            print(f"  [HPO] Sin espacio definido para '{nombre}'. Se omite.")
            continue

        resultado = optimizar_modelo(
            nombre=nombre,
            modelo=catalogo[nombre]["modelo"],
            X_train=X_train,
            y_train=y_train,
            espacio=espacios[nombre],
            n_iter=n_iter,
            cv_folds=cv_folds,
            seed=seed,
        )
        if resultado is None:
            continue
        catalogo[nombre]["modelo"] = resultado["mejor_modelo"]
        catalogo[nombre]["hiperparametros"] = resultado["best_params"]
        catalogo[nombre]["hpo"] = resultado["hpo"]

    return catalogo
