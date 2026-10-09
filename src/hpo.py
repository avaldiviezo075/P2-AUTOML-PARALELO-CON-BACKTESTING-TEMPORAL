"""Optimizacion de Hiperparametros (HPO) para el sistema AutoML.

Ejecuta RandomizedSearchCV sobre los modelos configurados en hpo_spaces.yaml
y retorna los mejores hiperparametros junto con el bloque de metadata 'hpo'
que se persiste en el JSON de cada modelo optimizado.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import yaml
from sklearn.model_selection import RandomizedSearchCV


def _cargar_espacios(ruta_yaml: str) -> Dict[str, Any]:
    """Carga los espacios de busqueda desde hpo_spaces.yaml.

    Args:
        ruta_yaml: Ruta al archivo de espacios de busqueda.

    Returns:
        Diccionario {nombre_modelo: espacio_de_busqueda}.
    """
    with open(ruta_yaml, "r", encoding="utf-8") as f:
        espacios = yaml.safe_load(f)
    # Convertir listas con null a listas con None (YAML null -> Python None)
    def _normalizar(espacio: Dict) -> Dict:
        """Convierte valores YAML null a None de Python en el espacio de busqueda.

        Args:
            espacio: Diccionario {parametro: lista_de_valores}.

        Returns:
            Mismo diccionario con 'null' y None convertidos a None de Python.
        """
        return {
            k: [None if v == "null" or v is None else v for v in vals]
            for k, vals in espacio.items()
        }
    return {nombre: _normalizar(esp) for nombre, esp in espacios.items()}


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
    """Ejecuta RandomizedSearchCV sobre un modelo y retorna resultados HPO.

    Args:
        nombre: Nombre del modelo.
        modelo: Estimador base sin optimizar.
        X_train: Matriz de entrenamiento.
        y_train: Vector objetivo.
        espacio: Espacio de hiperparametros a explorar.
        n_iter: Numero de combinaciones a probar.
        cv_folds: Numero de folds de validacion cruzada.
        seed: Semilla aleatoria.

    Returns:
        Diccionario con 'mejor_modelo', 'best_params' y bloque 'hpo',
        o None si la busqueda fallo (el modelo se entrena sin optimizar).
    """
    print(f"  [HPO] {nombre}: RandomizedSearchCV ({n_iter} iter, {cv_folds} folds)...")
    inicio = time.time()

    # Durante la HPO el estimador interno corre con n_jobs=1 para evitar
    # el crash de XGBoost (24 workers x 24 hilos = sobre-suscripcion).
    # Tras la busqueda, best_estimator_ se restaura a n_jobs=-1 para que
    # T_secuencial y T_paralelo se midan con la misma configuracion.
    if "n_jobs" in modelo.get_params():
        modelo.set_params(n_jobs=1)

    buscador = RandomizedSearchCV(
        estimator=modelo,
        param_distributions=espacio,
        n_iter=n_iter,
        cv=cv_folds,
        scoring="roc_auc",
        random_state=seed,
        n_jobs=n_jobs,
        refit=True,
    )
    try:
        buscador.fit(X_train, y_train)
    except Exception as error:
        print(f"  [HPO] {nombre} fallo ({type(error).__name__}: {error}). Se omite este modelo.")
        return None
    tiempo = time.time() - inicio

    print(f"  [HPO] {nombre}: mejor AUC CV = {buscador.best_score_:.4f} ({tiempo:.1f}s)")

    # Restaurar n_jobs=-1 en el mejor estimador para que T_secuencial
    # y T_paralelo se midan con la misma configuracion de hilos.
    mejor = buscador.best_estimator_
    if "n_jobs" in mejor.get_params():
        mejor.set_params(n_jobs=-1)

    return {
        "mejor_modelo": mejor,
        "best_params": buscador.best_params_,
        "hpo": {
            "strategy": "random_search",
            "n_trials": n_iter,
            "best_params": buscador.best_params_,
            "best_cv_score": round(float(buscador.best_score_), 4),
            "time_s": round(tiempo, 2),
        },
    }


def ejecutar_hpo(
    catalogo: Dict[str, Dict[str, Any]],
    X_train: Any,
    y_train: Any,
    config: Dict[str, Any],
) -> Dict[str, Dict[str, Any]]:
    """Orquesta la HPO para todos los modelos configurados.

    Solo optimiza los modelos listados en config['hpo']['modelos'].
    Los demas modelos pasan sin cambios.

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
    print("  HPO — Optimizacion de Hiperparametros")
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
            n_jobs=config.get("n_jobs", -1),
        )
        if resultado is None:
            continue
        catalogo[nombre]["modelo"] = resultado["mejor_modelo"]
        catalogo[nombre]["hiperparametros"] = resultado["best_params"]
        catalogo[nombre]["hpo"] = resultado["hpo"]

    return catalogo
