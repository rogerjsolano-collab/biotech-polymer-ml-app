# 🧬 BioPolymer ML Studio — Predicción de Límite Elástico en Copolímeros PHA

Aplicación web interactiva desarrollada en **Python + Streamlit** y desplegada en **GitHub Pages** mediante **stlite (Pyodide/WebAssembly)**, sin depender de `streamlit.io`.

## ¿Qué incluye esta aplicación?

1. **Simulador de Predicción ML (`HistGradientBoostingClassifier`)**
   - Basado en el notebook `Copia_de_Proyecto_IA_Biothecnology_V2.ipynb` y el dataset de **350,120 copolímeros PHA** (19 variables, 0 duplicados, 0 nulos).
   - **Auditoría de Data Leakage corregida**: En el notebook original `TS_y` permanecía en las entradas `X` pese a definir el objetivo (`alto_limite_elastico = TS_y > 26.0567 MPa`). En producción se excluyó `TS_y` y se entrenó `HistGradientBoostingClassifier` sobre los **280,096 registros de entrenamiento**, alcanzando **98.36% Accuracy**, **98.36% F1-Score** y **0.9991 ROC AUC** en 70,024 registros de prueba.
   - Inferencia exacta en NumPy (`data/model_hgb.json.gz`, diferencia máxima `1.16e-7` vs scikit-learn), medidor de probabilidad y gráfico de impacto local por variable.
2. **EDA Completo del Notebook (Interactivo con Plotly)**
   - Estadísticas descriptivas (`df.describe().T`), calidad de datos, balance de clases (50%/50%), grupos terminales (`end_group`), histogramas de las 14 variables numéricas, matriz de correlación completa, boxplots por clase y matriz de dispersión (Pairplot).
3. **Agente IA en GroqCloud (`openai/gpt-oss-120b`)**
   - Análisis automático tras cada predicción: captura los 13 valores de entrada, la clase predicha y la probabilidad para explicar el alcance del resultado, los factores físicos determinantes y la confianza de la decisión.
   - Chat interactivo para resolver dudas sobre la app, el EDA y el modelo de ML.
   - **Seguridad**: La API Key de GroqCloud nunca se almacena en el repositorio público; se ingresa de forma segura en la barra lateral y se comunica directamente desde el navegador con `api.groq.com`.

## Ejecución local

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Despliegue en GitHub Pages

Este repositorio está listo para **GitHub Pages** desde la rama `main` y carpeta raíz `/ (root)` mediante `index.html` (`@stlite/browser@1.14.0`).
