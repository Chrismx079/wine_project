"""
eda.py — Análisis Exploratorio de Datos (EDA) para el dataset WineQT
----------------------------------------------------------------------
Ejecutar desde la raíz del proyecto:
    python src/eda.py
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings

warnings.filterwarnings("ignore")

# ── Rutas ──────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH  = os.path.join(BASE_DIR, "data", "WineQT.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Paleta visual ──────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="muted")
PALETTE = "coolwarm"


# ─────────────────────────────────────────────────────────────────────────────
def cargar_datos(ruta: str = DATA_PATH) -> pd.DataFrame:
    """Carga el CSV y realiza una limpieza básica."""
    print("\n" + "═" * 60)
    print("  CARGA Y LIMPIEZA DE DATOS")
    print("═" * 60)

    df = pd.read_csv(ruta)
    print(f"  ✔  Dataset cargado: {df.shape[0]} filas × {df.shape[1]} columnas")

    # Eliminar columna 'Id' (no es una característica del vino)
    if "Id" in df.columns:
        df = df.drop(columns=["Id"])
        print("  ✔  Columna 'Id' eliminada (no es una característica)")

    # Valores nulos
    nulos = df.isnull().sum()
    print(f"\n  Valores nulos por columna:\n{nulos.to_string()}")
    if nulos.sum() == 0:
        print("  ✔  No se encontraron valores nulos")
    else:
        df = df.dropna()
        print(f"  ✔  Filas eliminadas con nulos — quedan {len(df)} filas")

    # Duplicados
    dup = df.duplicated().sum()
    print(f"\n  Filas duplicadas: {dup}")
    if dup > 0:
        df = df.drop_duplicates()
        print(f"  ✔  Duplicados eliminados — quedan {len(df)} filas")

    return df


# ─────────────────────────────────────────────────────────────────────────────
def estadisticas_descriptivas(df: pd.DataFrame) -> None:
    """Muestra estadísticas descriptivas en consola."""
    print("\n" + "═" * 60)
    print("  ESTADÍSTICAS DESCRIPTIVAS")
    print("═" * 60)
    pd.set_option("display.float_format", "{:.4f}".format)
    print(df.describe().T.to_string())

    print("\n  Distribución de la variable objetivo (quality):")
    counts = df["quality"].value_counts().sort_index()
    for k, v in counts.items():
        bar = "█" * int(v / counts.max() * 30)
        print(f"    {k}  {bar}  ({v} muestras, {v/len(df)*100:.1f}%)")


# ─────────────────────────────────────────────────────────────────────────────
def visualizar_distribuciones(df: pd.DataFrame) -> None:
    """Histogramas de todas las características numéricas."""
    print("\n  → Generando histogramas de distribuciones…")
    features = [c for c in df.columns if c != "quality"]
    n = len(features)
    cols = 4
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(18, rows * 3.5))
    axes = axes.flatten()

    for i, feat in enumerate(features):
        axes[i].hist(df[feat], bins=30, color="#4C72B0", edgecolor="white", alpha=0.85)
        axes[i].set_title(feat, fontsize=11, fontweight="bold")
        axes[i].set_xlabel("Valor")
        axes[i].set_ylabel("Frecuencia")

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Distribución de Características — Vinos Tintos", fontsize=14, y=1.01)
    plt.tight_layout()
    ruta = os.path.join(OUTPUT_DIR, "01_histogramas.png")
    plt.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"  ✔  Guardado: {ruta}")


# ─────────────────────────────────────────────────────────────────────────────
def visualizar_boxplots(df: pd.DataFrame) -> None:
    """Boxplots de cada característica agrupada por calidad."""
    print("\n  → Generando boxplots por calidad…")
    features = [c for c in df.columns if c != "quality"]
    n = len(features)
    cols = 4
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(18, rows * 4))
    axes = axes.flatten()

    for i, feat in enumerate(features):
        df.boxplot(column=feat, by="quality", ax=axes[i],
                   boxprops=dict(color="#4C72B0"),
                   medianprops=dict(color="#DD3333", linewidth=2),
                   whiskerprops=dict(color="#4C72B0"),
                   capprops=dict(color="#4C72B0"))
        axes[i].set_title(feat, fontsize=10, fontweight="bold")
        axes[i].set_xlabel("Calidad")
        axes[i].set_ylabel("")
        plt.sca(axes[i])
        plt.title(feat)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Boxplots por Nivel de Calidad", fontsize=14)
    plt.tight_layout()
    ruta = os.path.join(OUTPUT_DIR, "02_boxplots.png")
    plt.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"  ✔  Guardado: {ruta}")


# ─────────────────────────────────────────────────────────────────────────────
def matriz_correlacion(df: pd.DataFrame) -> None:
    """Heatmap de la matriz de correlación de Pearson."""
    print("\n  → Generando matriz de correlación…")
    corr = df.corr(numeric_only=True)

    fig, ax = plt.subplots(figsize=(12, 9))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap=PALETTE,
                center=0, linewidths=0.5, ax=ax,
                annot_kws={"size": 9})
    ax.set_title("Matriz de Correlación — Vinos Tintos", fontsize=14, pad=12)
    plt.tight_layout()
    ruta = os.path.join(OUTPUT_DIR, "03_correlacion.png")
    plt.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"  ✔  Guardado: {ruta}")

    # Correlaciones fuertes con 'quality'
    print("\n  Top correlaciones con 'quality':")
    top = corr["quality"].drop("quality").abs().sort_values(ascending=False)
    for feat, val in top.items():
        signo = "+" if corr["quality"][feat] > 0 else "-"
        print(f"    {feat:<25} {signo}{val:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
def visualizar_quality(df: pd.DataFrame) -> None:
    """Gráfica de barras de la distribución de calidad."""
    print("\n  → Generando gráfica de distribución de calidad…")
    counts = df["quality"].value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(counts.index, counts.values,
                  color=sns.color_palette("muted", len(counts)),
                  edgecolor="white", linewidth=1.2)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 8,
                str(int(bar.get_height())),
                ha="center", va="bottom", fontsize=11)
    ax.set_xlabel("Nivel de Calidad", fontsize=12)
    ax.set_ylabel("Número de Muestras", fontsize=12)
    ax.set_title("Distribución de Calidad del Vino", fontsize=14)
    ax.set_xticks(counts.index)
    plt.tight_layout()
    ruta = os.path.join(OUTPUT_DIR, "04_distribucion_quality.png")
    plt.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"  ✔  Guardado: {ruta}")


# ─────────────────────────────────────────────────────────────────────────────
def main() -> pd.DataFrame:
    print("\n" + "╔" + "═" * 58 + "╗")
    print("║  EDA — Análisis Exploratorio: Dataset de Vinos Tintos    ║")
    print("╚" + "═" * 58 + "╝")

    df = cargar_datos()
    estadisticas_descriptivas(df)
    visualizar_distribuciones(df)
    visualizar_boxplots(df)
    matriz_correlacion(df)
    visualizar_quality(df)

    # Guardar dataset limpio para los demás módulos
    ruta_limpio = os.path.join(BASE_DIR, "data", "WineQT_clean.csv")
    df.to_csv(ruta_limpio, index=False)
    print(f"\n  ✔  Dataset limpio guardado en: {ruta_limpio}")
    print("\n  EDA completado ✔\n")
    return df


if __name__ == "__main__":
    main()
