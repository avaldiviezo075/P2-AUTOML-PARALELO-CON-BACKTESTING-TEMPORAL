"""Orquestador del sistema AutoML - Venta Financiera.

Este modulo NO contiene logica de negocio: unicamente parsea argumentos,
carga la configuracion y encadena las etapas de preprocesamiento y
entrenamiento. El registro de artefactos (modelos, metadata y resumen)
se realiza dentro de src/training.py, al igual que la seleccion del
campeon, de acuerdo con la guia de la practica.

Uso:
    python main.py --input data/input --config config/config.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

import yaml

from src.preprocessing import ejecutar_preprocesamiento
from src.training import ejecutar_entrenamiento


def validar_ruta_segura(ruta: str) -> str:
    """Valida que la ruta este dentro del directorio de trabajo actual.

    Args:
        ruta: Ruta proporcionada por el usuario.

    Returns:
        Ruta resuelta como string.

    Raises:
        ValueError: Si la ruta apunta fuera del directorio de trabajo.
    """
    cwd = Path.cwd().resolve()
    ruta_resuelta = (cwd / ruta).resolve()
    if not str(ruta_resuelta).startswith(str(cwd)):
        raise ValueError(f"Ruta fuera del directorio de trabajo permitido: {ruta}")
    return str(ruta_resuelta)


def parsear_argumentos() -> argparse.Namespace:
    """Define y parsea los argumentos de linea de comandos.

    Returns:
        Namespace con los valores de --input y --config.
    """
    parsero = argparse.ArgumentParser(description="AutoML - Venta Financiera")
    parsero.add_argument("--input", required=True, help="Ruta al archivo CSV o directorio de datos.")
    parsero.add_argument("--config", required=True, help="Ruta al archivo de configuracion YAML.")
    parsero.add_argument("--parallel", action="store_true", default=None, help="Activa entrenamiento paralelo (sobreescribe config.yaml).")
    return parsero.parse_args()


def cargar_configuracion(ruta: str) -> Dict[str, Any]:
    """Lee el archivo de configuracion YAML.

    Args:
        ruta: Ruta al archivo config.yaml.

    Returns:
        Diccionario con la configuracion.
    """
    with open(ruta, "r", encoding="utf-8") as archivo:
        return yaml.safe_load(archivo)


def main() -> None:
    """Punto de entrada principal del pipeline."""
    print("=" * 60)
    print("  AutoML - Venta Financiera")
    print("=" * 60)

    argumentos = parsear_argumentos()
    config = cargar_configuracion(validar_ruta_segura(argumentos.config))
    config["input_dir"] = validar_ruta_segura(argumentos.input)
    # --parallel en CLI tiene precedencia sobre config.yaml
    if argumentos.parallel:
        config["parallel"] = True

    # training.py entrena, selecciona el campeon y guarda los artefactos
    # (se registran SIEMPRE, aunque no haya campeon: los 9 modelos
    # entrenados quedan como evidencia de la corrida).
    datos = ejecutar_preprocesamiento(config)
    resultado = ejecutar_entrenamiento(datos, config)

    campeon = resultado["campeon"]
    if campeon is None:
        print(
            "\nAdvertencia: ningun modelo cumplio los criterios de GetBestModel "
            "(decay/AUC). Se registraron todos los modelos entrenados sin "
            "declarar un campeon."
        )
    else:
        print(f"\n{'='*60}")
        print(f"  CAMPEON FINAL: {campeon['nombre']}")
        print(f"  AUC Test: {campeon['auc_test']:.4f} | Decay: {campeon['decay_percent']:.2f}%")
        bt = campeon.get("bloque_backtesting")
        if bt:
            alertas = bt.get("olas_con_alerta", [])
            print(f"  AUC promedio olas: {bt.get('avg_auc_backtest', 'N/A')}")
            print(f"  Decay promedio olas: {bt.get('avg_decay_pct', 'N/A')}%")
            if alertas:
                print(f"  ⚠ ALERTA DRIFT en olas: {', '.join(alertas)}")
            else:
                print("  Sin alertas de drift.")
        print(f"{'='*60}")


if __name__ == "__main__":
    main()