"""Metricas de monitoreo de drift (Practica 3, Seccion 7).

Funciones puras (sin I/O) para comparar la distribucion de un mes nuevo contra
una referencia: cortes por deciles, PSI y divergencia KL. Los cortes se calculan
una sola vez sobre la referencia y se reutilizan en todos los meses (D13).

Convencion de bins: con k cortes interiores e_1 < ... < e_k hay k+1 bins
(-inf, e_1], (e_1, e_2], ..., (e_k, +inf). Los nulos nunca entran al histograma:
se reportan aparte como porcentaje de nulos.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd


# =============================================================================
# Cortes y distribuciones
# =============================================================================

def calcular_cortes(valores: Iterable[float], n_cortes: int = 10) -> List[float]:
    """Calcula los cortes interiores por cuantiles sobre la referencia.

    Los nulos se ignoran. Los cortes repetidos (variables con muchos valores
    iguales, como las imputadas con 0) se eliminan, por lo que puede devolver
    menos de ``n_cortes - 1`` cortes. Una variable constante devuelve lista vacia
    (un unico bin).

    Args:
        valores: Valores de la variable en la referencia.
        n_cortes: Numero de bins deseado (10 = deciles).

    Returns:
        Lista ordenada y sin duplicados de cortes interiores.
    """
    v = pd.to_numeric(pd.Series(valores), errors="coerce").dropna().to_numpy(dtype=float)
    if v.size == 0 or n_cortes < 2:
        return []
    cuantiles = np.linspace(0.0, 1.0, n_cortes + 1)[1:-1]
    cortes = np.unique(np.quantile(v, cuantiles))
    # Un corte igual al maximo deja un bin vacio a la derecha: se descarta.
    cortes = cortes[cortes < v.max()]
    return [float(c) for c in cortes]


def distribucion_por_cortes(valores: Iterable[float], cortes: Sequence[float]) -> np.ndarray:
    """Proporcion de observaciones por bin segun los cortes de la referencia.

    Los nulos se excluyen del histograma. Los bins son cerrados a la derecha.

    Args:
        valores: Valores de la variable en el mes evaluado.
        cortes: Cortes interiores calculados sobre la referencia.

    Returns:
        Arreglo de longitud ``len(cortes) + 1`` que suma 1 (o ceros si no hay datos).
    """
    v = pd.to_numeric(pd.Series(valores), errors="coerce").dropna().to_numpy(dtype=float)
    n_bins = len(cortes) + 1
    if v.size == 0:
        return np.zeros(n_bins)
    indices = np.searchsorted(np.asarray(cortes, dtype=float), v, side="left")
    conteos = np.bincount(indices, minlength=n_bins).astype(float)
    return conteos / conteos.sum()


def porcentaje_nulos(valores: Iterable[Any]) -> float:
    """Porcentaje (0-100) de nulos de una variable.

    Args:
        valores: Valores de la variable.

    Returns:
        Porcentaje de valores nulos; 0.0 si no hay datos.
    """
    s = pd.Series(valores)
    return float(s.isna().mean() * 100) if len(s) else 0.0


def distribucion_categorica(
    valores: Iterable[Any], categorias_ref: Sequence[Any], otros: str = "Otros"
) -> Dict[str, float]:
    """Tabla de frecuencias relativas de una variable categorica.

    Las categorias que no existian en la referencia se agrupan en ``otros``;
    las de la referencia ausentes en el mes quedan con proporcion 0.

    Args:
        valores: Valores de la variable en el mes evaluado.
        categorias_ref: Categorias presentes en la referencia.
        otros: Etiqueta del grupo para categorias nuevas.

    Returns:
        Diccionario {categoria (str): proporcion}; incluye la clave ``otros``.
    """
    s = pd.Series(valores).dropna().astype(str)
    refs = [str(c) for c in categorias_ref]
    resultado: Dict[str, float] = {c: 0.0 for c in refs}
    resultado.setdefault(otros, 0.0)
    if len(s) == 0:
        return resultado
    for cat, n in s.value_counts().items():
        clave = cat if cat in refs else otros
        resultado[clave] += float(n)
    total = sum(resultado.values())
    return {k: v / total for k, v in resultado.items()}


# =============================================================================
# PSI y KL
# =============================================================================

def _alinear(ref: Sequence[float], act: Sequence[float], epsilon: float):
    """Convierte a arreglos, valida longitudes y reemplaza ceros por epsilon."""
    r = np.asarray(ref, dtype=float)
    a = np.asarray(act, dtype=float)
    if r.shape != a.shape:
        raise ValueError(f"Distribuciones de distinto tamano: {r.shape} vs {a.shape}")
    return np.clip(r, epsilon, None), np.clip(a, epsilon, None)


def psi(ref: Sequence[float], act: Sequence[float], epsilon: float = 1e-6) -> float:
    """Population Stability Index entre dos distribuciones discretas.

    PSI = sum((act_i - ref_i) * ln(act_i / ref_i)). Los ceros se reemplazan por
    ``epsilon`` para evitar divisiones por cero y logaritmos infinitos.

    Args:
        ref: Proporciones por bin en la referencia.
        act: Proporciones por bin en el mes evaluado.
        epsilon: Proporcion minima.

    Returns:
        Valor de PSI (>= 0). Una distribucion de un solo bin da 0.0.
    """
    if len(ref) <= 1:
        return 0.0
    r, a = _alinear(ref, act, epsilon)
    return float(np.sum((a - r) * np.log(a / r)))


def kl(ref: Sequence[float], act: Sequence[float], epsilon: float = 1e-6) -> float:
    """Divergencia KL del mes evaluado respecto a la referencia: KL(act || ref).

    KL = sum(act_i * ln(act_i / ref_i)). Los ceros se reemplazan por ``epsilon``.
    No es simetrica: mide cuanta informacion se pierde al describir el mes
    actual con la distribucion de referencia.

    Args:
        ref: Proporciones por bin en la referencia.
        act: Proporciones por bin en el mes evaluado.
        epsilon: Proporcion minima.

    Returns:
        Valor de KL (>= 0). Una distribucion de un solo bin da 0.0.
    """
    if len(ref) <= 1:
        return 0.0
    r, a = _alinear(ref, act, epsilon)
    return float(np.sum(a * np.log(a / r)))


def psi_categorica(
    ref: Dict[str, float], act: Dict[str, float], epsilon: float = 1e-6
) -> float:
    """PSI entre dos tablas de frecuencias categoricas.

    Args:
        ref: {categoria: proporcion} de la referencia.
        act: {categoria: proporcion} del mes (puede incluir categorias nuevas).
        epsilon: Proporcion minima.

    Returns:
        Valor de PSI sobre la union de categorias.
    """
    claves = sorted(set(ref) | set(act))
    return psi([ref.get(k, 0.0) for k in claves], [act.get(k, 0.0) for k in claves], epsilon)


def kl_categorica(
    ref: Dict[str, float], act: Dict[str, float], epsilon: float = 1e-6
) -> float:
    """Divergencia KL(act || ref) entre dos tablas de frecuencias categoricas.

    Args:
        ref: {categoria: proporcion} de la referencia.
        act: {categoria: proporcion} del mes.
        epsilon: Proporcion minima.

    Returns:
        Valor de KL sobre la union de categorias.
    """
    claves = sorted(set(ref) | set(act))
    return kl([ref.get(k, 0.0) for k in claves], [act.get(k, 0.0) for k in claves], epsilon)


# =============================================================================
# Semaforo y estado general (D12)
# =============================================================================

NIVELES = ["estable", "moderado", "alto"]


def clasificar_semaforo(valor: float, moderado: float, alto: float) -> str:
    """Clasifica un valor en el semaforo estable / moderado / alto.

    Args:
        valor: Valor de la metrica (PSI, KL, porcentaje, etc.).
        moderado: Umbral a partir del cual el nivel es moderado.
        alto: Umbral a partir del cual el nivel es alto.

    Returns:
        ``"estable"`` si valor < moderado, ``"moderado"`` si moderado <= valor < alto,
        ``"alto"`` si valor >= alto.
    """
    if valor >= alto:
        return "alto"
    if valor >= moderado:
        return "moderado"
    return "estable"


def peor_nivel(niveles: Iterable[str]) -> str:
    """Devuelve el peor nivel de una coleccion de niveles del semaforo.

    Args:
        niveles: Niveles (``estable``, ``moderado``, ``alto``).

    Returns:
        El de mayor severidad; ``"estable"`` si la coleccion esta vacia.
    """
    indices = [NIVELES.index(n) for n in niveles]
    return NIVELES[max(indices)] if indices else "estable"


def nivel_por_proporcion(
    niveles: Sequence[str], pct_moderado: float, pct_alto: float
) -> Dict[str, Any]:
    """Resume el nivel de una dimension a partir del porcentaje de variables en alerta.

    La dimension es ``alto`` si al menos ``pct_alto`` % de las variables esta en
    nivel alto; ``moderado`` si al menos ``pct_moderado`` % esta en moderado o
    alto; ``estable`` en otro caso. Evita que una sola variable inestable
    determine el estado de todo el mes.

    Args:
        niveles: Nivel de cada variable.
        pct_moderado: Porcentaje de variables (moderado o alto) que dispara moderado.
        pct_alto: Porcentaje de variables en alto que dispara alto.

    Returns:
        Diccionario con nivel, conteos y porcentajes.
    """
    n = len(niveles)
    n_alto = sum(1 for x in niveles if x == "alto")
    n_mod = sum(1 for x in niveles if x == "moderado")
    p_alto = n_alto / n * 100 if n else 0.0
    p_alerta = (n_alto + n_mod) / n * 100 if n else 0.0
    if p_alto >= pct_alto:
        nivel = "alto"
    elif p_alerta >= pct_moderado:
        nivel = "moderado"
    else:
        nivel = "estable"
    return {"nivel": nivel, "n_variables": n, "n_alto": n_alto, "n_moderado": n_mod,
            "n_en_alerta": n_alto + n_mod, "pct_alto": round(p_alto, 2),
            "pct_en_alerta": round(p_alerta, 2)}


# =============================================================================
# Deciles, grupos y matriz de transicion (Seccion 7.3)
# =============================================================================

def asignar_deciles(valores: Sequence[float], cortes: Sequence[float]) -> np.ndarray:
    """Asigna a cada valor su decil (1 = menor score) segun los cortes de la referencia.

    Args:
        valores: Scores del mes.
        cortes: Cortes interiores calculados sobre la referencia.

    Returns:
        Arreglo de enteros entre 1 y ``len(cortes) + 1``.
    """
    return np.searchsorted(np.asarray(cortes, dtype=float), np.asarray(valores, dtype=float),
                           side="left").astype(int) + 1


def asignar_grupos_referencia(
    puntuacion: Sequence[float], cortes: Sequence[float], n_grupos: int
) -> np.ndarray:
    """Asigna el grupo de ejecucion usando los cortes de puntuacion de la referencia.

    A diferencia del ``qcut`` de la campana (que reparte cada mes por cuantiles y
    por lo tanto siempre da 5 % en el grupo 1), esta asignacion usa cortes fijos
    de la referencia y permite ver si la puntuacion del mes se desplaza. El
    grupo 1 es el de mayor puntuacion.

    Args:
        puntuacion: Puntuacion ``puntuacion_tlv`` del mes.
        cortes: Cortes interiores de puntuacion de la referencia (n_grupos - 1).
        n_grupos: Numero de grupos de ejecucion.

    Returns:
        Arreglo de enteros entre 1 y ``n_grupos``.
    """
    bins = np.searchsorted(np.asarray(cortes, dtype=float), np.asarray(puntuacion, dtype=float),
                           side="left")
    return (n_grupos - bins).astype(int)


def proporciones_enteros(valores: Sequence[int], etiquetas: Sequence[int]) -> List[float]:
    """Proporcion de observaciones por etiqueta entera (grupo o decil).

    Args:
        valores: Etiquetas observadas.
        etiquetas: Etiquetas posibles, en el orden de salida.

    Returns:
        Lista de proporciones que suma 1 (ceros si no hay datos).
    """
    v = np.asarray(valores)
    total = len(v)
    return [float(np.sum(v == e) / total) if total else 0.0 for e in etiquetas]


def matriz_transicion(
    id_ant: Sequence[Any], dec_ant: Sequence[int], id_act: Sequence[Any],
    dec_act: Sequence[int], n_deciles: int = 10
) -> Dict[str, Any]:
    """Matriz de transicion de deciles entre el mes anterior y el actual.

    Solo cuenta los clientes presentes en ambos meses (por identificador).

    Args:
        id_ant: Identificadores de cliente del mes anterior.
        dec_ant: Decil de cada cliente en el mes anterior.
        id_act: Identificadores de cliente del mes actual.
        dec_act: Decil de cada cliente en el mes actual.
        n_deciles: Numero de deciles.

    Returns:
        Diccionario con ``n_clientes_comunes``, ``conteos`` y ``proporciones``
        (matrices n x n; filas = decil anterior, columnas = decil actual, las
        proporciones suman 1 por fila), y ``pct_mismo_decil`` y
        ``pct_cambio_2_o_mas``.
    """
    a = pd.DataFrame({"id": id_ant, "ant": dec_ant}).drop_duplicates("id")
    b = pd.DataFrame({"id": id_act, "act": dec_act}).drop_duplicates("id")
    comunes = a.merge(b, on="id", how="inner")
    conteos = np.zeros((n_deciles, n_deciles), dtype=int)
    if len(comunes):
        np.add.at(conteos, (comunes["ant"].to_numpy() - 1, comunes["act"].to_numpy() - 1), 1)
    sumas = conteos.sum(axis=1, keepdims=True)
    prop = np.divide(conteos, sumas, out=np.zeros_like(conteos, dtype=float), where=sumas > 0)
    n = int(len(comunes))
    mismo = float(np.trace(conteos) / n * 100) if n else 0.0
    saltos = np.abs(comunes["ant"].to_numpy() - comunes["act"].to_numpy()) if n else np.array([])
    return {
        "n_clientes_comunes": n,
        "conteos": conteos.tolist(),
        "proporciones": np.round(prop, 6).tolist(),
        "pct_mismo_decil": round(mismo, 2),
        "pct_cambio_2_o_mas": round(float(np.mean(saltos >= 2) * 100), 2) if n else 0.0,
    }
