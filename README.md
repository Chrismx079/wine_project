# 🍷 Clasificación de Calidad de Vinos — WineQT

Proyecto modularizado de EDA y clasificación supervisada sobre el dataset **WineQT** (vinos tintos).

## Estructura del proyecto

```
wine_project/
├── data/
│   ├── WineQT.csv              # Dataset original
│   ├── WineQT_clean.csv        # Generado por eda.py
│   ├── X_train.csv / y_train.csv
│   └── X_test.csv  / y_test.csv
├── models/
│   ├── mejor_modelo.pkl        # Modelo serializado
│   └── mejor_modelo_meta.json  # Metadatos del mejor modelo
├── outputs/                    # Gráficas generadas
├── src/
│   ├── eda.py                  # Análisis Exploratorio de Datos
│   ├── entrenamiento.py        # Entrenamiento de modelos
│   └── prueba.py               # Evaluación final
├── requirements.txt
└── README.md
```

## Instalación

```bash
pip install -r requirements.txt
```

## Uso — ejecutar desde la raíz del proyecto

```bash
# 1. Análisis exploratorio
python src/eda.py

# 2. Entrenar modelos y guardar el mejor
python src/entrenamiento.py

# 3. Evaluar el mejor modelo en datos de prueba
python src/prueba.py
```

## Dataset

- **Fuente**: WineQT (variante de Wine Quality, UCI)
- **Muestras**: 1 143 vinos tintos
- **Características**: 11 propiedades fisicoquímicas
- **Target**: `quality` (escala 3–8)

## Modelos entrenados

| Modelo               | Descripción                          |
|----------------------|--------------------------------------|
| Random Forest        | Ensemble de árboles de decisión      |
| SVM (RBF)            | Máquina de soporte vectorial         |
| Gradient Boosting    | Boosting secuencial de árboles       |

El mejor modelo (por F1-score ponderado) se serializa automáticamente con `pickle`.
