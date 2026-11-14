"""Posprocesamiento prescriptivo (Practica 3, Seccion 5).

Convierte la probabilidad de compra en una puntuacion de valor y en grupos de
ejecucion para la campana. La regla es la de la Seccion 5; los cortes
(``dist_ge``), las probabilidades de frescura y el relleno de nulos se leen de
config.yaml (bloque ``posprocesamiento``), no estan fijos en el codigo.

El grupo 1 concentra a los clientes de mayor puntuacion (5 % superior) y el
grupo 10 a los de menor puntuacion.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd


def calcular_puntuacion(df: pd.DataFrame, scores: np.ndarray, config: Dict[str, Any]) -> pd.DataFrame:
    """Calcula ``puntuacion_tlv`` de cada cliente (primera parte de la regla de la Seccion 5).

    Las variables de negocio (monto, prob_value_contact, grp_campecs06m) no entran
    al modelo: se leen del mes crudo solo para este paso.

    Args:
        df: Mes crudo sin target, con las variables de negocio y el identificador.
        scores: Probabilidad de compra por fila (mismo orden que ``df``).
        config: Configuracion completa (bloques ``posprocesamiento`` e ``inference``).

    Returns:
        DataFrame con ``codunicocli``, ``prob`` y ``puntuacion_tlv``.
    """
    pp = config["posprocesamiento"]
    col_id = config["inference"]["columna_id"]
    col_fres = pp["columna_frescura"]
    col_monto = pp["columna_monto"]
    col_pvc = pp["columna_prob_contacto"]
    frescura = pp["prob_frescura"]

    df_post = df[[col_id, col_fres, col_monto, col_pvc]].copy()
    df_post["prob"] = np.asarray(scores)
    df_post["prob_frescura"] = np.where(df_post[col_fres] == "G1", frescura["G1"],
                               np.where(df_post[col_fres] == "G2", frescura["G2"],
                               np.where(df_post[col_fres] == "G3", frescura["G3"],
                               np.where(df_post[col_fres] == "G4", frescura["G4"], frescura["otros"]))))
    df_post[col_pvc] = df_post[col_pvc].fillna(pp["fillna_prob_value_contact"])
    df_post["puntuacion_tlv"] = (df_post["prob"] * df_post[col_pvc]
                                 * np.log(df_post[col_monto] + 1) * df_post["prob_frescura"])
    return df_post[[col_id, "prob", "puntuacion_tlv"]]


def posprocesar(df: pd.DataFrame, scores: np.ndarray, config: Dict[str, Any]) -> pd.DataFrame:
    """Calcula puntuacion y grupo de ejecucion de cada cliente (regla de la Seccion 5).

    Args:
        df: Mes crudo sin target, con las variables de negocio y el identificador.
        scores: Probabilidad de compra por fila (mismo orden que ``df``).
        config: Configuracion completa (bloques ``posprocesamiento`` e ``inference``).

    Returns:
        DataFrame con ``codunicocli``, ``prob``, ``puntuacion_tlv`` y ``grupo_ejec_tlv``
        (grupo 1 = 5 % de mayor puntuacion).
    """
    dist_ge = config["posprocesamiento"]["dist_ge"]
    df_post = calcular_puntuacion(df, scores, config)
    n_grupos = len(dist_ge) - 1
    df_post["grupo_ejec_tlv"] = pd.qcut(df_post["puntuacion_tlv"], q=dist_ge,
                                        labels=list(range(n_grupos, 0, -1)))
    return df_post


def resumen_grupos(df_post: pd.DataFrame) -> pd.DataFrame:
    """Cuenta los clientes de cada grupo de ejecucion.

    Args:
        df_post: Salida de ``posprocesar``.

    Returns:
        DataFrame con ``grupo_ejec_tlv``, ``n_clientes`` y ``pct_clientes`` (suma 100),
        ordenado del grupo 1 al 10.
    """
    conteo = df_post["grupo_ejec_tlv"].astype(int).value_counts().sort_index()
    return pd.DataFrame({
        "grupo_ejec_tlv": conteo.index,
        "n_clientes": conteo.to_numpy(),
        "pct_clientes": (conteo / conteo.sum() * 100).round(4).to_numpy(),
    })
