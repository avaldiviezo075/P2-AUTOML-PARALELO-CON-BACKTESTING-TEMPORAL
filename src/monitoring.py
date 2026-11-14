"""Monitoreo de indicadores operativos de computo (Seccion 9 del parcial).

Captura CPU, RAM, GPU, tiempos de entrenamiento y tamano de modelos
por tarea del DAG y por modelo entrenado. Genera compute_logs.json
en el directorio de corrida.

Herramientas: psutil (CPU/RAM), subprocess nvidia-smi (GPU).
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from typing import Any, Dict, List

import psutil


# =============================================================================
# Captura de metricas del sistema
# =============================================================================

def capturar_cpu_ram() -> Dict[str, Any]:
    """Captura uso actual de CPU y RAM.

    Returns:
        Diccionario con cpu_percent, ram_used_mb, ram_total_mb, ram_percent.
    """
    mem = psutil.virtual_memory()
    return {
        "cpu_percent":  psutil.cpu_percent(interval=0.5),
        "cpu_count":    psutil.cpu_count(logical=True),
        "ram_used_mb":  round(mem.used  / 1024 / 1024, 1),
        "ram_total_mb": round(mem.total / 1024 / 1024, 1),
        "ram_percent":  round(mem.percent, 1),
    }


def capturar_gpu() -> Dict[str, Any]:
    """Captura uso de GPU via nvidia-smi si hay tarjeta disponible.

    Returns:
        Diccionario con gpu_disponible, gpu_nombre, gpu_util_percent,
        gpu_mem_used_mb, gpu_mem_total_mb. Si no hay GPU, gpu_disponible=False.
    """
    try:
        salida = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True, text=True, timeout=5,
        )
        if salida.returncode != 0 or not salida.stdout.strip():
            return {"gpu_disponible": False, "nota": "nvidia-smi no disponible"}

        linea = salida.stdout.strip().split("\n")[0]
        partes = [p.strip() for p in linea.split(",")]
        return {
            "gpu_disponible":   True,
            "gpu_nombre":       partes[0],
            "gpu_util_percent": float(partes[1]),
            "gpu_mem_used_mb":  float(partes[2]),
            "gpu_mem_total_mb": float(partes[3]),
        }
    except Exception:
        return {"gpu_disponible": False, "nota": "corrida solo en CPU"}


def tamano_modelo_kb(directorio: str, nombre: str) -> float:
    """Retorna el tamano en KB del archivo .pkl de un modelo.

    Args:
        directorio: Directorio de la corrida.
        nombre: Nombre del modelo.

    Returns:
        Tamano en KB, o 0.0 si el archivo no existe.
    """
    ruta = os.path.join(directorio, f"{nombre}_model.pkl")
    if os.path.exists(ruta):
        return round(os.path.getsize(ruta) / 1024, 1)
    return 0.0


# =============================================================================
# Registro por modelo
# =============================================================================

def registrar_log_modelo(
    nombre: str,
    tiempo_seg: float,
    directorio: str,
) -> Dict[str, Any]:
    """Captura y retorna el log de computo de un modelo entrenado.

    Args:
        nombre: Nombre del modelo.
        tiempo_seg: Tiempo de entrenamiento en segundos.
        directorio: Directorio de la corrida (para leer tamano del .pkl).

    Returns:
        Diccionario con metricas de computo del modelo.
    """
    return {
        "modelo":        nombre,
        "tiempo_seg":    round(tiempo_seg, 3),
        "pkl_size_kb":   tamano_modelo_kb(directorio, nombre),
        **capturar_cpu_ram(),
        **capturar_gpu(),
    }


# =============================================================================
# Generacion de compute_logs.json
# =============================================================================

def guardar_compute_logs(
    directorio: str,
    logs_modelos: List[Dict[str, Any]],
    logs_tareas: Dict[str, Any] | None = None,
) -> str:
    """Escribe compute_logs.json en el directorio de corrida.

    Args:
        directorio: Directorio de la corrida.
        logs_modelos: Lista de logs por modelo (de registrar_log_modelo).
        logs_tareas: Diccionario opcional con tiempos por tarea del DAG.

    Returns:
        Ruta del archivo generado.
    """
    contenido = {
        "sistema": capturar_cpu_ram(),
        "gpu":     capturar_gpu(),
        "modelos": logs_modelos,
    }
    if logs_tareas:
        contenido["tareas_dag"] = logs_tareas

    ruta = os.path.join(directorio, "compute_logs.json")
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(contenido, f, indent=4)
    print(f"[Monitoring] compute_logs.json guardado en: {ruta}")
    return ruta


# =============================================================================
# Monitoreo tecnologico de inferencia (Practica 3, Seccion 7.4)
# =============================================================================

def contar_filas_csv(ruta: str) -> int:
    """Cuenta las filas de datos de un CSV (lineas menos el encabezado) sin cargarlo.

    Args:
        ruta: Ruta del CSV.

    Returns:
        Numero de filas de datos.
    """
    total = 0
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            total += bloque.count(b"\n")
    return max(total - 1, 0)


def llegada_datos(
    n_filas: int, fecha: int, fecha_esperada: int, n_filas_anterior: int | None
) -> Dict[str, Any]:
    """Describe la llegada de los datos del mes: volumen, rango de fecha y fecha de proceso.

    Args:
        n_filas: Filas del mes recibido.
        fecha: Valor de ``p_fecinformacion`` del mes (formato AAAAMMDD).
        fecha_esperada: Valor de ``p_fecinformacion`` que correspondia al mes.
        n_filas_anterior: Filas del mes anterior (None si se desconoce).

    Returns:
        Diccionario con ``n_filas``, ``p_fecinformacion_min/max`` (el mes tiene una
        sola fecha), ``fecha_esperada``, ``fecha_coincide``, ``variacion_filas_pct``
        respecto al mes anterior y ``fecha_proceso`` (ISO, UTC).
    """
    from datetime import datetime, timezone
    variacion = None
    if n_filas_anterior:
        variacion = round((n_filas - n_filas_anterior) / n_filas_anterior * 100, 2)
    return {
        "n_filas": int(n_filas),
        "p_fecinformacion_min": int(fecha),
        "p_fecinformacion_max": int(fecha),
        "fecha_esperada": int(fecha_esperada),
        "fecha_coincide": int(fecha) == int(fecha_esperada),
        "n_filas_mes_anterior": n_filas_anterior,
        "variacion_filas_pct": variacion,
        "fecha_proceso": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
