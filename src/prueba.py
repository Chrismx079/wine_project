"""
prueba.py — Evaluación final del mejor modelo guardado
-------------------------------------------------------
Ejecutar desde la raíz del proyecto:
    python src/prueba.py
"""

import os
import pickle
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay
)

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

# ── Rutas ──────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR   = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
def cargar_modelo():
    """Carga el modelo serializado y sus metadatos."""
    ruta_modelo = os.path.join(MODELS_DIR, "mejor_modelo.pkl")
    ruta_meta   = os.path.join(MODELS_DIR, "mejor_modelo_meta.json")

    if not os.path.exists(ruta_modelo):
        raise FileNotFoundError(
            f"Modelo no encontrado en '{ruta_modelo}'.\n"
            "Ejecuta primero: python src/entrenamiento.py"
        )

    with open(ruta_modelo, "rb") as f:
        modelo = pickle.load(f)

    with open(ruta_meta, "r") as f:
        meta = json.load(f)

    print(f"  ✔  Modelo cargado : {meta['nombre']}")
    print(f"  ✔  F1 en training : {meta['f1']}")
    return modelo, meta


# ─────────────────────────────────────────────────────────────────────────────
def cargar_datos_prueba():
    """Carga X_test / y_test generados durante el entrenamiento."""
    ruta_X = os.path.join(DATA_DIR, "X_test.csv")
    ruta_y = os.path.join(DATA_DIR, "y_test.csv")

    # Si no existen los splits, reconstituir desde el dataset completo
    if not os.path.exists(ruta_X):
        print("  ⚠  Splits no encontrados — regenerando desde dataset original…")
        from sklearn.model_selection import train_test_split

        ruta_clean = os.path.join(DATA_DIR, "WineQT_clean.csv")
        ruta_orig  = os.path.join(DATA_DIR, "WineQT.csv")
        df = pd.read_csv(ruta_clean if os.path.exists(ruta_clean) else ruta_orig)
        if "Id" in df.columns:
            df = df.drop(columns=["Id"])

        X = df.drop(columns=["quality"])
        y = df["quality"]
        _, X_test, _, y_test = train_test_split(
            X, y, test_size=0.20, random_state=42, stratify=y
        )
    else:
        X_test = pd.read_csv(ruta_X)
        y_test = pd.read_csv(ruta_y).squeeze()

    print(f"  ✔  Datos de prueba cargados: {X_test.shape[0]} muestras")
    return X_test, y_test


# ─────────────────────────────────────────────────────────────────────────────
def evaluar_modelo(modelo, X_test, y_test, meta: dict):
    """Genera predicciones y calcula métricas finales."""
    print("\n" + "═" * 60)
    print("  EVALUACIÓN EN CONJUNTO DE PRUEBA")
    print("═" * 60)

    y_pred = modelo.predict(X_test)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec  = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1   = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    print(f"\n  Modelo evaluado : {meta['nombre']}")
    print(f"  {'─'*40}")
    print(f"  {'Métrica':<20} {'Test':>10}")
    print(f"  {'─'*40}")
    print(f"  {'Accuracy':<20} {acc:>10.4f}")
    print(f"  {'Precision (w)':<20} {prec:>10.4f}")
    print(f"  {'Recall (w)':<20} {rec:>10.4f}")
    print(f"  {'F1-Score (w)':<20} {f1:>10.4f}")
    print(f"  {'─'*40}")

    print(f"\n  Reporte completo por clase:\n{classification_report(y_test, y_pred, zero_division=0)}")

    return y_pred, {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


# ─────────────────────────────────────────────────────────────────────────────
def matriz_confusion(y_test, y_pred, nombre_modelo: str) -> None:
    """Grafica y guarda la matriz de confusión."""
    print("\n  → Generando matriz de confusión…")
    clases = sorted(np.unique(np.concatenate([y_test, y_pred])))
    cm = confusion_matrix(y_test, y_pred, labels=clases)

    fig, ax = plt.subplots(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=clases)
    disp.plot(ax=ax, cmap="Blues", colorbar=True, xticks_rotation="horizontal")
    ax.set_title(f"Matriz de Confusión — {nombre_modelo}", fontsize=13, pad=12)
    ax.set_xlabel("Clase Predicha", fontsize=11)
    ax.set_ylabel("Clase Real", fontsize=11)
    plt.tight_layout()
    ruta = os.path.join(OUTPUT_DIR, "07_matriz_confusion.png")
    plt.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"  ✔  Guardado: {ruta}")


# ─────────────────────────────────────────────────────────────────────────────
def grafica_metricas_finales(metricas_test: dict, meta: dict) -> None:
    """Barra comparativa de las métricas en el conjunto de prueba."""
    print("\n  → Generando gráfica de métricas finales…")
    nombres  = list(metricas_test.keys())
    valores  = list(metricas_test.values())
    colores  = sns.color_palette("muted", len(nombres))

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(nombres, valores, color=colores, edgecolor="white", linewidth=1.2)
    for bar, val in zip(bars, valores):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{val:.4f}", ha="center", va="bottom", fontsize=11)

    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Puntuación", fontsize=12)
    ax.set_title(f"Métricas Finales en Conjunto de Prueba\n{meta['nombre']}", fontsize=13)
    plt.tight_layout()
    ruta = os.path.join(OUTPUT_DIR, "08_metricas_finales.png")
    plt.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"  ✔  Guardado: {ruta}")


# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("\n" + "╔" + "═" * 58 + "╗")
    print("║  PRUEBA — Evaluación Final del Mejor Modelo              ║")
    print("╚" + "═" * 58 + "╝\n")

    modelo, meta    = cargar_modelo()
    X_test, y_test  = cargar_datos_prueba()
    y_pred, metricas = evaluar_modelo(modelo, X_test, y_test, meta)

    matriz_confusion(y_test, y_pred, meta["nombre"])
    grafica_metricas_finales(metricas, meta)

    print("\n  ╔" + "═" * 50 + "╗")
    print(f"  ║  RESULTADO FINAL — {meta['nombre']:<30}║")
    print(f"  ║  Accuracy : {metricas['accuracy']:.4f}  |  F1 : {metricas['f1']:.4f}  " + " " * 12 + "║")
    print("  ╚" + "═" * 50 + "╝")
    print("\n  Evaluación final completada ✔\n")


if __name__ == "__main__":
    main()
