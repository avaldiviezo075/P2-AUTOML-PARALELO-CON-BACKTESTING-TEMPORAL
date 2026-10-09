"""Entrenamiento paralelo de modelos para el sistema AutoML.

Orquesta el entrenamiento simultaneo de todos los modelos del catalogo
usando joblib.Parallel + delayed. Detecta GPU automaticamente y configura
XGBoost/CatBoost para usarla cuando esta disponible. Mide y reporta el
speed-up respecto al modo secuencial.
"""

from __future__ import annotations

import subprocess
import time
from typing import Any, Dict, List, Tuple

from joblib import Parallel, delayed, cpu_count

from src.evaluation import calcular_auc


def _clonar_catalogo(catalogo: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Crea copias frescas (sin entrenar) de todos los modelos del catalogo.

    Evita que la medicion secuencial deje modelos fitteados que luego
    joblib.Parallel deba serializar, lo que infla t_parallel_s.

    Args:
        catalogo: Diccionario original de modelos.

    Returns:
        Nuevo diccionario con estimadores clonados via get_params().
    """
    from sklearn.base import clone
    clonado = {}
    for nombre, entrada in catalogo.items():
        try:
            modelo_clon = clone(entrada["modelo"])
        except Exception:
            modelo_clon = type(entrada["modelo"])(**entrada["modelo"].get_params())
        clonado[nombre] = {**entrada, "modelo": modelo_clon}
    return clonado

def detectar_gpu() -> bool:
    """Detecta si hay GPU NVIDIA disponible en el sistema.

    Returns:
        True si nvidia-smi responde correctamente, False en caso contrario.
    """
    try:
        resultado = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5,
        )
        disponible = resultado.returncode == 0 and bool(resultado.stdout.strip())
        if disponible:
            print(f"[Parallelism] GPU detectada: {resultado.stdout.strip()}")
        else:
            print("[Parallelism] Sin GPU detectada. Usando CPU.")
        return disponible
    except Exception:
        print("[Parallelism] Sin GPU detectada. Usando CPU.")
        return False


def _aplicar_gpu_a_modelo(nombre: str, modelo: Any) -> Any:
    """Reconfigura un modelo para usar GPU si es compatible.

    Args:
        nombre: Nombre del modelo en el catalogo.
        modelo: Estimador instanciado.

    Returns:
        Estimador con parametros GPU aplicados (o el mismo si no aplica).
    """
    try:
        clase = type(modelo).__name__
        if clase == "XGBClassifier":
            modelo.set_params(device="cuda", tree_method="hist")
        elif clase == "CatBoostClassifier":
            modelo.set_params(task_type="GPU")
        elif clase == "LGBMClassifier":
            # LightGBM requiere compilacion especial para GPU; se deja en CPU
            print(f"  [Parallelism] {nombre}: LightGBM sin soporte GPU nativo, continua en CPU.")
    except Exception as e:
        print(f"  [Parallelism] {nombre}: no se pudo aplicar GPU ({e}). Continua en CPU.")
    return modelo


def _entrenar_uno(
    nombre: str,
    entrada: Dict[str, Any],
    X_train: Any,
    y_train: Any,
    usar_gpu: bool,
    n_jobs_modelo: int = 1,
) -> Dict[str, Any] | None:
    """Entrena (solo fit) un modelo individual. Diseñado para ejecutarse en paralelo.

    Las metricas NO se calculan aqui: t_seq/t_par deben reflejar
    exclusivamente el costo de entrenamiento (ver _calcular_metricas).

    Args:
        nombre: Nombre del modelo.
        entrada: Diccionario con 'modelo' e 'hiperparametros'.
        X_train: Matriz de entrenamiento.
        y_train: Vector objetivo de entrenamiento.
        usar_gpu: Si True, intenta configurar GPU en modelos compatibles.
        n_jobs_modelo: n_jobs interno a aplicar (1 en paralelo para evitar
            sobre-suscripcion; -1 en secuencial = conserva el del modelo).

    Returns:
        Diccionario con modelo entrenado y tiempo de fit, o None si fallo.
    """
    modelo = entrada["modelo"]
    # Solo se setea n_jobs si el modelo lo EXPOENE en get_params (XGB, LightGBM,
    # KNN). CatBoost valida parametros en fit() y truena con "Unknown option
    # {n_jobs}" si se le inyecta un parametro que no conoce.
    if n_jobs_modelo != -1 and "n_jobs" in modelo.get_params():
        modelo.set_params(n_jobs=n_jobs_modelo)
    if usar_gpu:
        modelo = _aplicar_gpu_a_modelo(nombre, modelo)

    inicio = time.time()
    try:
        modelo.fit(X_train, y_train)
    except Exception as error:
        print(f"  [Parallelism] {nombre} fallo: {error}. Se omite.")
        return None
    tiempo = time.time() - inicio

    hiperparametros = modelo.get_params() if hasattr(modelo, "get_params") else entrada.get("hiperparametros", {})

    return {
        "nombre": nombre,
        "modelo": modelo,
        "hiperparametros": hiperparametros,
        "tiempo_seg": tiempo,
        "hpo": entrada.get("hpo"),
    }


def _calcular_metricas(
    resultados: List[Dict[str, Any]],
    X_train: Any,
    y_train: Any,
    X_test: Any,
    y_test: Any,
) -> List[Dict[str, Any]]:
    """Calcula AUC train/test post-entrenamiento, fuera de la ventana medida.

    Restaura n_jobs=-1 en los modelos que lo exponen para que la inferencia
    (en especial KNN sobre cientos de miles de filas) no quede ejecutandose
    a un solo hilo dentro de cada worker.

    Args:
        resultados: Registros con el modelo ya entrenado (sin metricas).
        X_train, y_train, X_test, y_test: Datos de entrenamiento y test.

    Returns:
        Los mismos registros con auc_train/auc_test y hiperparametros finales.
    """
    for registro in resultados:
        modelo = registro["modelo"]
        if "n_jobs" in modelo.get_params():
            modelo.set_params(n_jobs=-1)
        registro["hiperparametros"] = modelo.get_params()
        registro["auc_train"] = calcular_auc(modelo, X_train, y_train)
        registro["auc_test"] = calcular_auc(modelo, X_test, y_test)
    return resultados


def _medir_secuencial(
    catalogo: Dict[str, Dict[str, Any]],
    X_train: Any,
    y_train: Any,
    usar_gpu: bool,
) -> float:
    """Entrena todos los modelos en secuencia (solo fit) y mide el tiempo total.

    Los resultados se descartan: esta funcion existe unicamente para medir
    T_secuencial sobre clones frescos. n_jobs_modelo=-1 conserva el n_jobs
    original de cada modelo (comportamiento P1 del modo secuencial).

    Args:
        catalogo: Diccionario de modelos (clones sin entrenar).
        X_train, y_train: Datos de entrenamiento.
        usar_gpu: Si True, aplica configuracion GPU.

    Returns:
        Tiempo total en segundos.
    """
    inicio = time.time()
    for nombre, entrada in catalogo.items():
        _entrenar_uno(nombre, entrada, X_train, y_train, usar_gpu, n_jobs_modelo=-1)
    return time.time() - inicio


def entrenar_paralelo(
    catalogo: Dict[str, Dict[str, Any]],
    X_train: Any,
    y_train: Any,
    X_test: Any,
    y_test: Any,
    config: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Entrena todos los modelos en paralelo y calcula el speed-up.

    Medicion en dos fases (ambas ventanas miden SOLO fit, sin metricas):
      Fase 1 (medida):  T_secuencial (for-loop sobre clones) vs
                        T_paralelo (joblib.Parallel) sobre los mismos datos.
      Fase 2 (no medida): AUC train/test en el proceso padre, con n_jobs
                        restaurado a -1 (KNN sobre 201k filas a 1 hilo
                        distorsionaria por completo el speed-up).

    Args:
        catalogo: Diccionario de modelos de construir_modelos() (post-HPO).
        X_train: Matriz de entrenamiento.
        y_train: Vector objetivo de entrenamiento.
        X_test: Matriz de test.
        y_test: Vector objetivo de test.
        config: Configuracion del sistema.

    Returns:
        Tupla (resultados, bloque_parallelism) donde bloque_parallelism
        contiene backend, n_workers, t_sequential_s, t_parallel_s, speed_up
        y compute_device.
    """
    n_jobs = config.get("n_jobs", -1)
    use_gpu_cfg = config.get("use_gpu", "auto")

    # Deteccion de GPU
    if use_gpu_cfg == "auto":
        usar_gpu = detectar_gpu()
    elif use_gpu_cfg is True:
        usar_gpu = True
    else:
        usar_gpu = False

    n_workers_real = cpu_count() if n_jobs == -1 else n_jobs
    compute_device = "gpu" if usar_gpu else "cpu"
    items = list(catalogo.items())

    # FASE 1 (MEDIDA): solo fit, sobre clones frescos para no sesgar t_par
    print(f"\n[Parallelism] Midiendo T_secuencial ({len(items)} modelos, solo fit)...")
    catalogo_clon = _clonar_catalogo(catalogo)
    t_seq = _medir_secuencial(catalogo_clon, X_train, y_train, usar_gpu)
    print(f"[Parallelism] T_secuencial = {t_seq:.2f}s")

    print(f"[Parallelism] Entrenando en paralelo (n_jobs={n_jobs}, solo fit)...")
    inicio_par = time.time()
    resultados_raw = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_entrenar_uno)(nombre, entrada, X_train, y_train, usar_gpu, 1)
        for nombre, entrada in items
    )
    t_par = time.time() - inicio_par
    print(f"[Parallelism] T_paralelo = {t_par:.2f}s")

    resultados = [r for r in resultados_raw if r is not None]

    # FASE 2 (NO MEDIDA): metricas fuera del reloj de speed-up
    print("[Parallelism] Calculando metricas (fuera de la ventana medida)...")
    _calcular_metricas(resultados, X_train, y_train, X_test, y_test)

    speed_up = round(t_seq / t_par, 2) if t_par > 0 else 1.0

    print(f"[Parallelism] Speed-up = {speed_up:.2f}x | device = {compute_device}")

    bloque_parallelism = {
        "backend": "joblib",
        "joblib_backend": "loky",
        "n_workers": n_workers_real,
        "t_sequential_s": round(t_seq, 2),
        "t_parallel_s": round(t_par, 2),
        "speed_up": speed_up,
        "compute_device": compute_device,
    }

    return resultados, bloque_parallelism
