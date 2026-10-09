"""Visualizaciones del campeon P1 (CatBoost).

Genera dos graficas a partir del modelo guardado en la corrida P1:
  1. Curva Precision-Recall con el punto de corte optimo (F1 maximo) marcado.
  2. Matriz de confusion con el umbral optimo aplicado.

Las imagenes se guardan en el directorio de la corrida P1:
  data/output/2026-09-22_20-38-56/

Uso:
    python src/visualizaciones_p1.py
"""

from __future__ import annotations

import os
import pickle

import matplotlib.pyplot as plt
import numpy as np
import yaml
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    confusion_matrix,
    precision_recall_curve,
)

# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------
CORRIDA_P1 = "data/output/2026-09-22_20-38-56"
MODELO_PKL = os.path.join(CORRIDA_P1, "catb_model.pkl")
CONFIG_PATH = "config/config.yaml"

UMBRAL_OPTIMO = 0.1283   # valor exacto del JSON de P1
F1_EN_UMBRAL  = 0.2584


def _cargar_config(ruta: str) -> dict:
    with open(ruta, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _preparar_datos(config: dict):
    """Reproduce exactamente el preprocesamiento de P1 con semilla=42."""
    import sys, pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    from src.preprocessing import ejecutar_preprocesamiento
    datos = ejecutar_preprocesamiento(config)
    return datos["X_test"], datos["y_test"]


def _cargar_modelo(ruta: str):
    with open(ruta, "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------------------
# Grafica 1 — Curva Precision-Recall con punto de corte
# ---------------------------------------------------------------------------
def graficar_precision_recall(
    y_test: np.ndarray,
    probs: np.ndarray,
    umbral: float,
    f1_umbral: float,
    directorio: str,
) -> None:
    """Genera y guarda la curva Precision-Recall con el umbral optimo marcado.

    Args:
        y_test: Vector de etiquetas reales.
        probs: Probabilidades predichas por el modelo.
        umbral: Umbral optimo que maximiza F1.
        f1_umbral: Valor de F1 en el umbral optimo.
        directorio: Carpeta donde se guarda la imagen.
    """
    precision, recall, umbrales = precision_recall_curve(y_test, probs)

    # Calcular F1 en cada umbral para marcar el maximo
    f1_scores = (
        2 * (precision[:-1] * recall[:-1])
        / (precision[:-1] + recall[:-1] + 1e-12)
    )

    # Encontrar precision y recall en el umbral optimo
    idx = np.argmin(np.abs(umbrales - umbral))
    p_opt = precision[idx]
    r_opt = recall[idx]

    fig, ax = plt.subplots(figsize=(9, 6))

    # Curva principal
    ax.plot(recall, precision, color="#2563eb", linewidth=2, label="Curva Precision-Recall")

    # Linea base (clasificador aleatorio con tasa de positivos 3.34%)
    tasa_positivos = y_test.mean()
    ax.axhline(
        y=tasa_positivos,
        color="#94a3b8",
        linestyle="--",
        linewidth=1.2,
        label=f"Clasificador aleatorio (baseline = {tasa_positivos:.2%})",
    )

    # Punto de corte optimo
    ax.scatter(
        r_opt, p_opt,
        color="#dc2626",
        s=120,
        zorder=5,
        label=f"Umbral optimo = {umbral:.4f}  |  F1 = {f1_umbral:.4f}",
    )
    ax.annotate(
        f"  umbral={umbral:.4f}\n  F1={f1_umbral:.4f}\n  P={p_opt:.3f} | R={r_opt:.3f}",
        xy=(r_opt, p_opt),
        xytext=(r_opt + 0.05, p_opt + 0.05),
        fontsize=9,
        color="#dc2626",
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2),
    )

    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title(
        "Curva Precision-Recall — CatBoost (Campeon P1)\n"
        "Corrida: 2026-09-22 | sample=10% | seed=42",
        fontsize=13,
        fontweight="bold",
    )
    ax.legend(fontsize=10, loc="upper right")
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    ax.grid(True, alpha=0.3)

    ruta = os.path.join(directorio, "catb_precision_recall.png")
    fig.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Curva Precision-Recall guardada en: {ruta}")


# ---------------------------------------------------------------------------
# Grafica 2 — Matriz de confusion con umbral optimo
# ---------------------------------------------------------------------------
def graficar_matriz_confusion(
    y_test: np.ndarray,
    probs: np.ndarray,
    umbral: float,
    directorio: str,
) -> None:
    """Genera y guarda la matriz de confusion con el umbral optimo aplicado.

    Args:
        y_test: Vector de etiquetas reales.
        probs: Probabilidades predichas por el modelo.
        umbral: Umbral optimo que maximiza F1.
        directorio: Carpeta donde se guarda la imagen.
    """
    y_pred = (probs >= umbral).astype(int)
    cm = confusion_matrix(y_test, y_pred)

    tn, fp, fn, tp = cm.ravel()
    total = len(y_test)
    precision_val = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall_val    = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1_val        = (
        2 * precision_val * recall_val / (precision_val + recall_val)
        if (precision_val + recall_val) > 0 else 0
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["No compra (0)", "Compra (1)"],
    )
    disp.plot(
        ax=ax,
        colorbar=False,
        cmap="Blues",
        values_format="d",
    )

    ax.set_title(
        f"Matriz de Confusion — CatBoost (Campeon P1)\n"
        f"Umbral optimo = {umbral:.4f}  |  F1 = {f1_val:.4f}",
        fontsize=12,
        fontweight="bold",
        pad=15,
    )

    # Subtitulo con metricas clave
    subtitulo = (
        f"Total test: {total:,}  |  Positivos reales: {tp+fn:,} ({(tp+fn)/total:.2%})\n"
        f"VP={tp:,}  FP={fp:,}  FN={fn:,}  VN={tn:,}\n"
        f"Precision={precision_val:.4f}  Recall={recall_val:.4f}  F1={f1_val:.4f}"
    )
    fig.text(
        0.5, -0.04, subtitulo,
        ha="center", fontsize=9,
        color="#374151",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f1f5f9", alpha=0.8),
    )

    ruta = os.path.join(directorio, "catb_confusion_matrix.png")
    fig.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Matriz de confusion guardada en: {ruta}")
    print(f"     VP={tp:,} | FP={fp:,} | FN={fn:,} | VN={tn:,}")
    print(f"     Precision={precision_val:.4f} | Recall={recall_val:.4f} | F1={f1_val:.4f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    print("=" * 60)
    print("  VISUALIZACIONES P1 — CatBoost campeon")
    print("=" * 60)

    config = _cargar_config(CONFIG_PATH)

    print("\n[1/3] Cargando modelo CatBoost desde P1...")
    modelo = _cargar_modelo(MODELO_PKL)
    print(f"      Modelo cargado: {type(modelo).__name__}")

    print("\n[2/3] Regenerando datos de test (seed=42, sample=10%)...")
    X_test, y_test = _preparar_datos(config)
    print(f"      X_test: {X_test.shape} | Positivos: {y_test.sum():,} ({y_test.mean():.2%})")

    print("\n[3/3] Calculando probabilidades y generando graficas...")
    probs = modelo.predict_proba(X_test)[:, 1]

    graficar_precision_recall(y_test, probs, UMBRAL_OPTIMO, F1_EN_UMBRAL, CORRIDA_P1)
    graficar_matriz_confusion(y_test, probs, UMBRAL_OPTIMO, CORRIDA_P1)

    print("\n" + "=" * 60)
    print(f"  Imagenes guardadas en: {CORRIDA_P1}")
    print("  - catb_precision_recall.png")
    print("  - catb_confusion_matrix.png")
    print("=" * 60)


if __name__ == "__main__":
    main()
