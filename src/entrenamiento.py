"""
entrenamiento.py — Entrenamiento y evaluación de modelos de clasificación
--------------------------------------------------------------------------
Ejecutar desde la raíz del proyecto:
    python src/entrenamiento.py

Modelos entrenados:
    1. Random Forest Classifier
    2. Support Vector Machine (SVM)
    3. Gradient Boosting Classifier  (bonus)
"""

import os
import pickle
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

# ── Rutas ──────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH   = os.path.join(BASE_DIR, "data", "WineQT_clean.csv")
MODELS_DIR  = os.path.join(BASE_DIR, "models")
OUTPUT_DIR  = os.path.join(BASE_DIR, "outputs")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE    = 0.20


# ─────────────────────────────────────────────────────────────────────────────
def cargar_y_preparar(ruta: str = DATA_PATH):
    """Carga el dataset limpio y separa features / target."""
    # Si no existe el dataset limpio, usar el original
    if not os.path.exists(ruta):
        ruta = os.path.join(BASE_DIR, "data", "WineQT.csv")
    df = pd.read_csv(ruta)
    if "Id" in df.columns:
        df = df.drop(columns=["Id"])

    X = df.drop(columns=["quality"])
    y = df["quality"]
    print(f"  Dataset cargado: {X.shape[0]} muestras, {X.shape[1]} características")
    print(f"  Clases de calidad: {sorted(y.unique())}")
    return X, y


# ─────────────────────────────────────────────────────────────────────────────
def dividir_datos(X, y):
    """Divide en train/test con estratificación."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )
    print(f"\n  División train/test:")
    print(f"    Entrenamiento : {len(X_train)} muestras ({100*(1-TEST_SIZE):.0f}%)")
    print(f"    Prueba        : {len(X_test)}  muestras ({100*TEST_SIZE:.0f}%)")

    # Guardar splits para prueba.py
    X_train.to_csv(os.path.join(BASE_DIR, "data", "X_train.csv"), index=False)
    X_test.to_csv(os.path.join(BASE_DIR, "data",  "X_test.csv"),  index=False)
    y_train.to_csv(os.path.join(BASE_DIR, "data", "y_train.csv"), index=False)
    y_test.to_csv(os.path.join(BASE_DIR, "data",  "y_test.csv"),  index=False)

    return X_train, X_test, y_train, y_test


# ─────────────────────────────────────────────────────────────────────────────
def definir_modelos() -> dict:
    """Retorna un diccionario con pipelines (scaler + clasificador)."""
    modelos = {
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=200,
                max_depth=None,
                min_samples_split=4,
                random_state=RANDOM_STATE,
                n_jobs=-1
            ))
        ]),
        "SVM (RBF)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(
                C=10,
                kernel="rbf",
                gamma="scale",
                random_state=RANDOM_STATE,
                probability=True
            ))
        ]),
        "Gradient Boosting": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(
                n_estimators=200,
                learning_rate=0.1,
                max_depth=4,
                random_state=RANDOM_STATE
            ))
        ]),
    }
    return modelos


# ─────────────────────────────────────────────────────────────────────────────
def calcular_metricas(nombre, y_test, y_pred) -> dict:
    """Calcula y muestra accuracy, precision, recall y F1."""
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec  = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1   = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    print(f"\n  ── {nombre} ──")
    print(f"    Accuracy  : {acc:.4f}")
    print(f"    Precision : {prec:.4f}")
    print(f"    Recall    : {rec:.4f}")
    print(f"    F1-Score  : {f1:.4f}")
    print(f"\n  Reporte completo:\n{classification_report(y_test, y_pred, zero_division=0)}")

    return {"modelo": nombre, "accuracy": acc, "precision": prec,
            "recall": rec, "f1": f1}


# ─────────────────────────────────────────────────────────────────────────────
def entrenar_y_evaluar(modelos, X_train, X_test, y_train, y_test) -> pd.DataFrame:
    """Entrena todos los modelos y recolecta métricas."""
    print("\n" + "═" * 60)
    print("  ENTRENAMIENTO Y EVALUACIÓN DE MODELOS")
    print("═" * 60)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    resultados = []
    modelos_entrenados = {}

    for nombre, pipeline in modelos.items():
        print(f"\n  Entrenando: {nombre}…")
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        # Validación cruzada en train
        cv_scores = cross_val_score(pipeline, X_train, y_train,
                                    cv=cv, scoring="accuracy", n_jobs=-1)
        print(f"    CV Accuracy (5-fold): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

        metricas = calcular_metricas(nombre, y_test, y_pred)
        metricas["cv_mean"] = cv_scores.mean()
        metricas["cv_std"]  = cv_scores.std()
        resultados.append(metricas)
        modelos_entrenados[nombre] = pipeline

    return pd.DataFrame(resultados), modelos_entrenados


# ─────────────────────────────────────────────────────────────────────────────
def comparar_modelos(df_resultados: pd.DataFrame) -> None:
    """Gráfica de comparación de métricas entre modelos."""
    print("\n  → Generando gráfica comparativa de modelos…")
    metricas = ["accuracy", "precision", "recall", "f1"]
    x = np.arange(len(df_resultados))
    width = 0.2

    fig, ax = plt.subplots(figsize=(12, 6))
    colores = sns.color_palette("muted", len(metricas))

    for i, met in enumerate(metricas):
        ax.bar(x + i * width, df_resultados[met], width,
               label=met.capitalize(), color=colores[i], edgecolor="white")

    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(df_resultados["modelo"], fontsize=11)
    ax.set_ylabel("Puntuación", fontsize=12)
    ax.set_title("Comparación de Métricas por Modelo", fontsize=14)
    ax.set_ylim(0, 1.1)
    ax.legend(loc="lower right")
    plt.tight_layout()
    ruta = os.path.join(OUTPUT_DIR, "05_comparacion_modelos.png")
    plt.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"  ✔  Guardado: {ruta}")


# ─────────────────────────────────────────────────────────────────────────────
def importancia_features(mejor_nombre, mejor_modelo, X: pd.DataFrame) -> None:
    """Muestra importancia de features si el modelo la soporta."""
    clf = mejor_modelo.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        print("\n  → Generando gráfica de importancia de características…")
        importancias = pd.Series(clf.feature_importances_, index=X.columns)
        importancias = importancias.sort_values(ascending=True)

        fig, ax = plt.subplots(figsize=(9, 6))
        importancias.plot(kind="barh", ax=ax,
                          color=sns.color_palette("muted", len(importancias)),
                          edgecolor="white")
        ax.set_title(f"Importancia de Características — {mejor_nombre}", fontsize=13)
        ax.set_xlabel("Importancia", fontsize=11)
        plt.tight_layout()
        ruta = os.path.join(OUTPUT_DIR, "06_importancia_features.png")
        plt.savefig(ruta, dpi=150, bbox_inches="tight")
        plt.show()
        print(f"  ✔  Guardado: {ruta}")


# ─────────────────────────────────────────────────────────────────────────────
def guardar_mejor_modelo(df_resultados, modelos_entrenados) -> str:
    """Guarda el modelo con mejor F1-score."""
    mejor_fila = df_resultados.loc[df_resultados["f1"].idxmax()]
    mejor_nombre = mejor_fila["modelo"]
    mejor_modelo  = modelos_entrenados[mejor_nombre]

    ruta_modelo = os.path.join(MODELS_DIR, "mejor_modelo.pkl")
    ruta_meta   = os.path.join(MODELS_DIR, "mejor_modelo_meta.json")

    with open(ruta_modelo, "wb") as f:
        pickle.dump(mejor_modelo, f)

    meta = {
        "nombre": mejor_nombre,
        "accuracy":  round(float(mejor_fila["accuracy"]), 4),
        "precision": round(float(mejor_fila["precision"]), 4),
        "recall":    round(float(mejor_fila["recall"]), 4),
        "f1":        round(float(mejor_fila["f1"]), 4),
        "cv_mean":   round(float(mejor_fila["cv_mean"]), 4),
    }
    with open(ruta_meta, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n  ╔{'═'*50}╗")
    print(f"  ║  MEJOR MODELO: {mejor_nombre:<33}║")
    print(f"  ║  F1-Score    : {mejor_fila['f1']:.4f}{' '*34}║")
    print(f"  ╚{'═'*50}╝")
    print(f"\n  ✔  Modelo guardado en : {ruta_modelo}")
    print(f"  ✔  Metadatos en       : {ruta_meta}")
    return mejor_nombre


# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("\n" + "╔" + "═" * 58 + "╗")
    print("║  ENTRENAMIENTO — Clasificación de Calidad de Vinos       ║")
    print("╚" + "═" * 58 + "╝")

    X, y = cargar_y_preparar()
    X_train, X_test, y_train, y_test = dividir_datos(X, y)
    modelos = definir_modelos()
    df_resultados, modelos_entrenados = entrenar_y_evaluar(
        modelos, X_train, X_test, y_train, y_test
    )

    print("\n" + "═" * 60)
    print("  RESUMEN DE MÉTRICAS")
    print("═" * 60)
    print(df_resultados[["modelo", "accuracy", "precision", "recall", "f1",
                          "cv_mean", "cv_std"]].to_string(index=False))

    comparar_modelos(df_resultados)

    mejor_nombre = guardar_mejor_modelo(df_resultados, modelos_entrenados)
    importancia_features(mejor_nombre, modelos_entrenados[mejor_nombre], X)

    print("\n  Entrenamiento completado ✔\n")


if __name__ == "__main__":
    main()
