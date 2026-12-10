"""
BioPolymer ML Studio — Aplicación Streamlit interactiva para predicción de límite elástico
en copolímeros biodegradables PHA, EDA completo del notebook y Agente IA en GroqCloud.

Compatible con ejecución local (`streamlit run app.py`) y despliegue estático en
GitHub Pages mediante stlite (Pyodide/WebAssembly).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from groq_agent import (
    DEFAULT_GROQ_MODEL,
    RECOMMENDED_MODELS,
    build_system_prompt,
    call_groq_chat,
    generate_prediction_commentary,
    get_initial_api_key,
    list_groq_models,
)
from ml_engine import FEATURE_METADATA, PortableHGBModel

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

# ---------------------------------------------------------------------------
# Configuración de página y estilos visuales limpios / modernos
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="BioPolymer ML Studio | PHA & GroqCloud",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    :root {
        --brand-primary: #0F766E;
        --brand-dark: #115E59;
        --brand-soft: #F0FDFA;
        --slate-900: #0F172A;
        --slate-600: #475569;
        --border-subtle: #E2E8F0;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1280px;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #134E4A 100%);
        color: #FFFFFF;
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        margin-bottom: 1.25rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.08);
    }
    .hero-banner h1 {
        color: #FFFFFF;
        font-size: 1.65rem;
        font-weight: 700;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.01em;
    }
    .hero-banner p {
        color: #CCFBF1;
        font-size: 0.95rem;
        margin: 0;
        line-height: 1.45;
    }
    .verdict-card-high {
        background: linear-gradient(135deg, #ECFDF5 0%, #D1FAE5 100%);
        border-left: 6px solid #059669;
        border-radius: 12px;
        padding: 1.15rem 1.35rem;
        margin-bottom: 0.75rem;
    }
    .verdict-card-low {
        background: linear-gradient(135deg, #EFF6FF 0%, #DBEAFE 100%);
        border-left: 6px solid #2563EB;
        border-radius: 12px;
        padding: 1.15rem 1.35rem;
        margin-bottom: 0.75rem;
    }
    .verdict-title {
        font-size: 1.22rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0 0 0.25rem 0;
    }
    .verdict-sub {
        font-size: 0.92rem;
        color: #334155;
        margin: 0;
    }
    .ai-card {
        background: #F8FAFC;
        border: 1px solid #CBD5E1;
        border-left: 5px solid #0F766E;
        border-radius: 12px;
        padding: 1.15rem 1.3rem;
    }
    .section-kicker {
        text-transform: uppercase;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        color: #0F766E;
        margin-bottom: 0.15rem;
    }
    div[data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        padding: 0.75rem 0.95rem;
        border-radius: 10px;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Carga eficiente y cacheada de modelo, EDA y muestra estratificada
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Cargando modelo HistGradientBoosting...")
def load_model() -> PortableHGBModel:
    return PortableHGBModel.load(DATA_DIR / "model_hgb.json.gz")


@st.cache_data(show_spinner="Cargando resumen estadístico del EDA...")
def load_eda_summary() -> dict:
    with open(DATA_DIR / "eda_summary.json", "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner="Cargando muestra estratificada de polímeros...")
def load_sample_df() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "sample_polymers.csv")
    df["clase_label"] = df["alto_limite_elastico"].map(
        {0: "Bajo / Estándar (≤26.06 MPa)", 1: "Alto (>26.06 MPa)"}
    )
    return df


model = load_model()
eda = load_eda_summary()
sample_df = load_sample_df()
prod = eda["production_model"]
ds_info = eda["dataset_info"]

# ---------------------------------------------------------------------------
# Inicialización de estado de sesión
# ---------------------------------------------------------------------------
if "groq_api_key" not in st.session_state:
    st.session_state["groq_api_key"] = get_initial_api_key()
if "groq_models" not in st.session_state:
    st.session_state["groq_models"] = list(RECOMMENDED_MODELS)
if "groq_selected_model" not in st.session_state:
    st.session_state["groq_selected_model"] = DEFAULT_GROQ_MODEL
if "groq_status_msg" not in st.session_state:
    st.session_state["groq_status_msg"] = ""
if "auto_ai_commentary" not in st.session_state:
    st.session_state["auto_ai_commentary"] = True
if "latest_prediction" not in st.session_state:
    st.session_state["latest_prediction"] = None
if "latest_ai_commentary" not in st.session_state:
    st.session_state["latest_ai_commentary"] = ""
if "prediction_history" not in st.session_state:
    st.session_state["prediction_history"] = []
if "chat_messages" not in st.session_state:
    st.session_state["chat_messages"] = []

# Inicializar valores del formulario con la mediana real del dataset
for col in model.feature_cols:
    key = f"inp_{col}"
    if key not in st.session_state:
        st.session_state[key] = round(float(model.feature_stats[col]["median"]), 4)


def apply_preset(values: Dict[str, float]) -> None:
    for col, val in values.items():
        st.session_state[f"inp_{col}"] = round(float(val), 4)


# ---------------------------------------------------------------------------
# Barra lateral: Configuración GroqCloud + Ficha del Modelo
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🧬 BioPolymer ML Studio")
    st.caption("Clasificador de Límite Elástico en Copolímeros PHA")
    st.divider()

    st.markdown("#### 🤖 Agente GroqCloud")
    st.caption("Cuenta configurada: `rogerjsolano@gmail.com`")

    api_key_input = st.text_input(
        "Groq API Key",
        value=st.session_state["groq_api_key"],
        type="password",
        placeholder="gsk_...",
        help=(
            "Tu clave permanece únicamente en la memoria local de tu navegador "
            "para comunicarse directamente con api.groq.com y nunca se guarda en el repositorio público."
        ),
    )
    if api_key_input != st.session_state["groq_api_key"]:
        st.session_state["groq_api_key"] = api_key_input.strip()

    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        if st.button("Verificar API", use_container_width=True):
            ok, models_found, msg = list_groq_models(st.session_state["groq_api_key"])
            st.session_state["groq_models"] = models_found
            st.session_state["groq_status_msg"] = ("ok" if ok else "err", msg)
            if ok and st.session_state["groq_selected_model"] not in models_found:
                st.session_state["groq_selected_model"] = models_found[0]
    with col_btn2:
        if st.button("Limpiar Key", use_container_width=True):
            st.session_state["groq_api_key"] = ""
            st.session_state["groq_status_msg"] = ""
            st.rerun()

    if st.session_state["groq_status_msg"]:
        kind, msg = st.session_state["groq_status_msg"]
        if kind == "ok":
            st.success(msg)
        else:
            st.error(msg)
    elif st.session_state["groq_api_key"]:
        st.info(f"API Key cargada · Modelo: `{st.session_state['groq_selected_model']}`")
    else:
        st.warning("Ingresa tu Groq API Key para activar el análisis IA y el chat.")

    available_models = st.session_state["groq_models"]
    default_idx = (
        available_models.index(st.session_state["groq_selected_model"])
        if st.session_state["groq_selected_model"] in available_models
        else 0
    )
    selected_model = st.selectbox(
        "Modelo LLM en GroqCloud",
        options=available_models,
        index=default_idx,
        help="Por defecto usa openai/gpt-oss-120b. Pulsa 'Verificar API' para cargar todos los modelos activos de tu cuenta.",
    )
    st.session_state["groq_selected_model"] = selected_model

    st.session_state["auto_ai_commentary"] = st.toggle(
        "Analizar predicción automáticamente con IA",
        value=st.session_state["auto_ai_commentary"],
        help="Al evaluar un polímero, el agente captura las entradas y probabilidad y redacta un comentario técnico.",
    )

    st.divider()
    st.markdown("#### 📌 Modelo Activo")
    st.markdown(
        f"""
        - **Algoritmo:** `HistGradientBoostingClassifier`
        - **Dataset:** `{ds_info['rows']:,}` copolímeros PHA
        - **Entrenamiento / Test:** `{prod['train_rows']:,}` / `{prod['test_rows']:,}`
        - **Accuracy (Test):** `{prod['accuracy']*100:.2f}%`
        - **ROC AUC (Test):** `{prod['roc_auc']:.4f}`
        - **Umbral Target:** `TS_y > {ds_info['target_threshold_TS_y']:.2f} MPa`
        """
    )

# ---------------------------------------------------------------------------
# Encabezado principal
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <h1>🧬 BioPolymer ML Studio — Predicción de Límite Elástico en Copolímeros PHA</h1>
        <p>
            Plataforma interactiva de Machine Learning basada en el notebook <b>Proyecto IA Biotechnology</b>
            (350,120 registros · HistGradientBoosting · ROC AUC 0.9991) con EDA completo y agente científico en <b>GroqCloud</b>.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Pestañas principales
# ---------------------------------------------------------------------------
tab_predict, tab_eda, tab_models, tab_chat = st.tabs(
    [
        "🎯 Predicción & Análisis IA",
        "📊 EDA Completo (Notebook)",
        "🏆 Evaluación de Modelos",
        "🤖 Asistente IA (GroqCloud)",
    ]
)

# ===========================================================================
# TAB 1: PREDICCIÓN INTERACTIVA + ANÁLISIS AUTOMÁTICO CON GROQCLOUD
# ===========================================================================
with tab_predict:
    st.markdown('<div class="section-kicker">Simulador de Polímeros</div>', unsafe_allow_html=True)
    st.subheader("Evalúa las propiedades físicas de un polímero y obtén su probabilidad")
    st.caption(
        "Carga un ejemplo real del dataset con un clic o ajusta las 13 propiedades físicas, térmicas y de permeabilidad. "
        "El modelo predice si el polímero supera la mediana del límite elástico (**TS_y > 26.06 MPa**)."
    )

    # Botones de presets reales del dataset
    presets = eda.get("presets", [])
    preset_cols = st.columns(len(presets) + 1)
    short_names = [
        "🧪 Rígido (Alto)",
        "⚖️ Caso Frontera (~50%)",
        "🪢 Flexible (Bajo)",
        "🔥 Alta Barrera Térmica",
    ]
    for i, preset in enumerate(presets):
        btn_label = short_names[i] if i < len(short_names) else preset["label"]
        with preset_cols[i]:
            if st.button(
                btn_label,
                key=f"preset_{i}",
                use_container_width=True,
                help=f"{preset['label']} | TS_y real: {preset['actual_TS_y']} MPa",
            ):
                apply_preset(preset["values"])
                st.rerun()
    with preset_cols[-1]:
        if st.button("↺ Medianas", use_container_width=True, help="Restablecer todos los campos a la mediana del dataset"):
            apply_preset({c: model.feature_stats[c]["median"] for c in model.feature_cols})
            st.rerun()

    # Formulario de entrada dividido en 3 bloques claros
    with st.form("polymer_prediction_form", border=True):
        c_mech, c_therm, c_perm = st.columns([1.05, 1.0, 1.15], gap="large")

        with c_mech:
            st.markdown("##### ⚙️ Mecánicas y Composición")
            for col in ["YM", "TS_b", "eps_b", "comp"]:
                meta = FEATURE_METADATA[col]
                st_info = model.feature_stats[col]
                step = 0.05 if col == "comp" else (10.0 if col == "YM" else 1.0)
                st.number_input(
                    f"{meta['label']} [{meta['unit']}]",
                    min_value=float(round(st_info["min"] - abs(st_info["std"]), 4)),
                    max_value=float(round(st_info["max"] + abs(st_info["std"]), 4)),
                    step=step,
                    format="%.4f" if col == "comp" else "%.2f",
                    key=f"inp_{col}",
                    help=f"{meta['desc']} Rango dataset: [{st_info['min']:.2f}, {st_info['max']:.2f}] · Mediana: {st_info['median']:.2f}",
                )

        with c_therm:
            st.markdown("##### 🌡️ Propiedades Térmicas")
            for col in ["Tg", "Tm", "Td"]:
                meta = FEATURE_METADATA[col]
                st_info = model.feature_stats[col]
                st.number_input(
                    f"{meta['label']} [{meta['unit']}]",
                    min_value=float(round(st_info["min"] - 50.0, 2)),
                    max_value=float(round(st_info["max"] + 50.0, 2)),
                    step=1.0,
                    format="%.2f",
                    key=f"inp_{col}",
                    help=f"{meta['desc']} Rango dataset: [{st_info['min']:.2f}, {st_info['max']:.2f}] K · Mediana: {st_info['median']:.2f} K",
                )
            st.info(
                "💡 **Referencia rápida:** Los polímeros con `YM > 650 MPa`, `TS_b > 27 MPa` y menor elongación (`eps_b`) "
                "tienden a clasificar en **Alto Límite Elástico**."
            )

        with c_perm:
            st.markdown("##### 💨 Permeabilidad a Gases (Barrer)")
            p_left, p_right = st.columns(2)
            perm_cols = ["perm_O2", "perm_CO2", "perm_He", "perm_N2", "perm_CH4", "perm_H2"]
            for idx, col in enumerate(perm_cols):
                meta = FEATURE_METADATA[col]
                st_info = model.feature_stats[col]
                target_col = p_left if idx % 2 == 0 else p_right
                with target_col:
                    st.number_input(
                        f"{col} (Barrer)",
                        min_value=float(round(st_info["min"] - 2.0, 4)),
                        max_value=float(round(st_info["max"] + 5.0, 4)),
                        step=0.05,
                        format="%.4f",
                        key=f"inp_{col}",
                        help=f"{meta['desc']} Rango: [{st_info['min']:.3f}, {st_info['max']:.3f}] · Mediana: {st_info['median']:.3f}",
                    )

        submit_pred = st.form_submit_button(
            "🚀 Predecir Límite Elástico y Analizar con Agente IA",
            type="primary",
            use_container_width=True,
        )

    if submit_pred:
        user_inputs = {col: float(st.session_state[f"inp_{col}"]) for col in model.feature_cols}
        pred_result = model.predict_one(user_inputs)
        st.session_state["latest_prediction"] = {
            "inputs": user_inputs,
            "result": pred_result,
        }
        st.session_state["prediction_history"].insert(
            0,
            {
                "Clase": "Alto" if pred_result["predicted_class"] == 1 else "Bajo/Estándar",
                "P(Alto) %": round(pred_result["prob_high"] * 100, 2),
                "Certeza": pred_result["confidence_label"],
                "YM (MPa)": round(user_inputs["YM"], 1),
                "TS_b (MPa)": round(user_inputs["TS_b"], 1),
                "eps_b (%)": round(user_inputs["eps_b"], 1),
                "Tg (K)": round(user_inputs["Tg"], 1),
                "Tm (K)": round(user_inputs["Tm"], 1),
            },
        )
        st.session_state["prediction_history"] = st.session_state["prediction_history"][:15]

        # Captura automática por el agente GroqCloud
        if st.session_state["auto_ai_commentary"] and st.session_state["groq_api_key"]:
            with st.spinner(
                f"Consultando al agente GroqCloud ({st.session_state['groq_selected_model']}) sobre el resultado..."
            ):
                ok, commentary = generate_prediction_commentary(
                    api_key=st.session_state["groq_api_key"],
                    model=st.session_state["groq_selected_model"],
                    eda_summary=eda,
                    inputs=user_inputs,
                    result=pred_result,
                )
                st.session_state["latest_ai_commentary"] = commentary if ok else f"⚠️ {commentary}"
        else:
            st.session_state["latest_ai_commentary"] = ""

    # Panel de Resultados
    latest = st.session_state.get("latest_prediction")
    if latest:
        res = latest["result"]
        inp = latest["inputs"]
        st.divider()
        st.markdown('<div class="section-kicker">Resultado del Modelo ML</div>', unsafe_allow_html=True)

        card_class = "verdict-card-high" if res["predicted_class"] == 1 else "verdict-card-low"
        emoji = "✅" if res["predicted_class"] == 1 else "📘"
        st.markdown(
            f"""
            <div class="{card_class}">
                <div class="verdict-title">{emoji} Categoría Predicha: {res['predicted_label']}</div>
                <p class="verdict-sub">
                    Probabilidad de <b>Alto Límite Elástico</b>: <b>{res['prob_high']*100:.2f}%</b> ·
                    Probabilidad <b>Bajo / Estándar</b>: <b>{res['prob_low']*100:.2f}%</b> ·
                    Nivel de Certeza: <b>{res['confidence_label']}</b>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Prob. Alto Límite Elástico", f"{res['prob_high']*100:.2f}%")
        m2.metric("Prob. Bajo / Estándar", f"{res['prob_low']*100:.2f}%")
        m3.metric("Confianza de Decisión", res["confidence_label"])
        m4.metric("Umbral Mediana TS_y", f"{model.threshold_tsy:.2f} MPa")

        col_g1, col_g2 = st.columns([1.0, 1.35], gap="large")
        with col_g1:
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number+delta",
                    value=res["prob_high"] * 100,
                    number={"suffix": "%", "valueformat": ".2f"},
                    delta={"reference": 50.0, "suffix": " pp vs frontera"},
                    title={"text": "Probabilidad de Alto Límite Elástico", "font": {"size": 15}},
                    gauge={
                        "axis": {"range": [0, 100], "tickwidth": 1},
                        "bar": {"color": "#059669" if res["predicted_class"] == 1 else "#2563EB"},
                        "steps": [
                            {"range": [0, 35], "color": "#DBEAFE"},
                            {"range": [35, 65], "color": "#FEF3C7"},
                            {"range": [65, 100], "color": "#D1FAE5"},
                        ],
                        "threshold": {
                            "line": {"color": "#0F172A", "width": 3},
                            "thickness": 0.78,
                            "value": 50,
                        },
                    },
                )
            )
            fig_gauge.update_layout(height=300, margin=dict(l=20, r=20, t=55, b=15))
            st.plotly_chart(fig_gauge, use_container_width=True)

        with col_g2:
            top_c = res["contributions"][:8][::-1]
            df_c = pd.DataFrame(top_c)
            colors = ["#059669" if d >= 0 else "#2563EB" for d in df_c["delta_prob"]]
            fig_imp = go.Figure(
                go.Bar(
                    x=df_c["delta_prob"] * 100,
                    y=df_c["feature"],
                    orientation="h",
                    marker_color=colors,
                    text=[f"{v*100:+.1f} pp" for v in df_c["delta_prob"]],
                    textposition="outside",
                    customdata=np.stack([df_c["user_value"], df_c["dataset_median"]], axis=-1),
                    hovertemplate=(
                        "<b>%{y}</b><br>"
                        "Impacto en P(Alto): %{x:+.2f} pp<br>"
                        "Valor ingresado: %{customdata[0]:.3f}<br>"
                        "Mediana dataset: %{customdata[1]:.3f}<extra></extra>"
                    ),
                )
            )
            fig_imp.update_layout(
                title="Factores Locales que Impulsaron esta Predicción (vs Mediana)",
                xaxis_title="Cambio en P(Alto Límite Elástico) [puntos porcentuales]",
                yaxis_title="",
                height=300,
                margin=dict(l=15, r=45, t=45, b=35),
                plot_bgcolor="#FFFFFF",
            )
            fig_imp.add_vline(x=0, line_width=1, line_color="#64748B")
            st.plotly_chart(fig_imp, use_container_width=True)

        # Panel de Comentario del Agente IA GroqCloud
        st.markdown('<div class="section-kicker">Análisis Interpretativo del Agente GroqCloud</div>', unsafe_allow_html=True)
        head_ai1, head_ai2 = st.columns([3.2, 1.0])
        with head_ai1:
            st.caption(
                f"Modelo LLM activo: `{st.session_state['groq_selected_model']}` · "
                "Captura automáticamente las 13 variables de entrada, la categoría y la probabilidad."
            )
        with head_ai2:
            regen_ai = st.button("✨ Analizar con GroqCloud", use_container_width=True)

        if regen_ai:
            if not st.session_state["groq_api_key"]:
                st.warning("Ingresa tu Groq API Key en la barra lateral izquierda para ejecutar el análisis IA.")
            else:
                with st.spinner(f"Generando análisis con {st.session_state['groq_selected_model']}..."):
                    ok, commentary = generate_prediction_commentary(
                        api_key=st.session_state["groq_api_key"],
                        model=st.session_state["groq_selected_model"],
                        eda_summary=eda,
                        inputs=inp,
                        result=res,
                    )
                    st.session_state["latest_ai_commentary"] = commentary if ok else f"⚠️ {commentary}"

        if st.session_state["latest_ai_commentary"]:
            st.markdown('<div class="ai-card">', unsafe_allow_html=True)
            st.markdown(st.session_state["latest_ai_commentary"])
            st.markdown("</div>", unsafe_allow_html=True)
        else:
            st.info(
                "Ingresa tu **Groq API Key** en la barra lateral y pulsa **✨ Analizar con GroqCloud** "
                "para obtener el análisis detallado del alcance del resultado y la probabilidad con `openai/gpt-oss-120b`."
            )

        if st.session_state["prediction_history"]:
            with st.expander("🕒 Historial reciente de predicciones de esta sesión", expanded=False):
                st.dataframe(pd.DataFrame(st.session_state["prediction_history"]), use_container_width=True)

# ===========================================================================
# TAB 2: EDA COMPLETO DEL NOTEBOOK
# ===========================================================================
with tab_eda:
    st.markdown('<div class="section-kicker">Análisis Exploratorio de Datos</div>', unsafe_allow_html=True)
    st.subheader("EDA Completo del Notebook (`Copia_de_Proyecto_IA_Biothecnology_V2.ipynb`)")
    st.caption(
        "Todas las estadísticas descriptivas, distribuciones y correlaciones fueron calculadas sobre los "
        "**350,120 registros completos** del dataset de copolímeros PHA; los gráficos de dispersión y puntos utilizan "
        "una muestra estratificada exacta de 1,500 registros para interactividad fluida."
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Registros Totales", f"{ds_info['rows']:,}")
    k2.metric("Columnas", f"{ds_info['columns']} (14 num · 5 obj)")
    k3.metric("Duplicados", f"{ds_info['duplicates']}")
    k4.metric("Valores Nulos", f"{ds_info['nulls']}")
    k5.metric("Balance de Clases", "50.0% / 50.0%")

    eda_sub1, eda_sub2, eda_sub3, eda_sub4, eda_sub5 = st.tabs(
        [
            "📋 Resumen & Calidad",
            "📈 Distribuciones (14 vars)",
            "🔥 Correlación",
            "📦 Boxplots & Dispersión",
            "🔬 Pairplot & Datos",
        ]
    )

    # Subtab 1: Estadísticas descriptivas, calidad y categóricas (Cells 1-5, 7, 11)
    with eda_sub1:
        st.markdown("#### Estadísticas Descriptivas (`df.describe().T`) — 350,120 registros")
        desc_rows = []
        for col, st_v in eda["describe"].items():
            desc_rows.append(
                {
                    "Variable": col,
                    "Media": st_v["mean"],
                    "Desv. Est.": st_v["std"],
                    "Mínimo": st_v["min"],
                    "P25": st_v["p25"],
                    "Mediana (P50)": st_v["median"],
                    "P75": st_v["p75"],
                    "Máximo": st_v["max"],
                }
            )
        st.dataframe(pd.DataFrame(desc_rows), use_container_width=True, hide_index=True)

        c_bal, c_cat = st.columns([1, 1.3], gap="large")
        with c_bal:
            st.markdown("#### Distribución de la Variable Objetivo (`alto_limite_elastico`)")
            fig_bal = px.bar(
                x=["Bajo / Estándar (≤26.06 MPa)", "Alto (>26.06 MPa)"],
                y=[ds_info["class_balance"]["class_0_count"], ds_info["class_balance"]["class_1_count"]],
                color=["Clase 0", "Clase 1"],
                color_discrete_sequence=["#2563EB", "#059669"],
                text=[f"{ds_info['class_balance']['class_0_count']:,} (50%)", f"{ds_info['class_balance']['class_1_count']:,} (50%)"],
                labels={"x": "Clase", "y": "Número de polímeros"},
            )
            fig_bal.update_layout(showlegend=False, height=320, margin=dict(l=15, r=15, t=20, b=20))
            st.plotly_chart(fig_bal, use_container_width=True)
            st.caption(
                "Al estar perfectamente balanceadas (50/50), no se requiere sobremuestreo SMOTE (verificado en Celda 12 del notebook)."
            )

        with c_cat:
            st.markdown("#### Variables Categóricas y Químicas (`names`, `end_group`, `smiles`)")
            st.markdown(
                f"- **`names`**: `{ds_info['unique_names']}` categoría única (`['pha' 'pha']` en el 100% de las filas).\n"
                f"- **`end_group`**: `{ds_info['unique_end_group']}` grupos terminales únicos (codificados con One-Hot Encoding en Celda 11).\n"
                "- **`smiles`**: cadenas químicas vectorizadas con TF-IDF de caracteres (n-gramas 1–4 → 279 features en Celda 7)."
            )
            top_eg = pd.DataFrame(
                list(ds_info["top_end_groups"].items()), columns=["end_group", "Registros"]
            )
            fig_eg = px.bar(
                top_eg.iloc[::-1],
                x="Registros",
                y="end_group",
                orientation="h",
                color_discrete_sequence=["#0F766E"],
                title="Top 10 Grupos Terminales (end_group)",
            )
            fig_eg.update_layout(height=280, margin=dict(l=10, r=15, t=40, b=15), yaxis_title="")
            st.plotly_chart(fig_eg, use_container_width=True)

    # Subtab 2: Distribuciones de las 14 variables numéricas (Cell 6)
    with eda_sub2:
        st.markdown("#### Distribuciones de las 14 Variables Numéricas (Celda 6 del Notebook)")
        view_mode = st.radio(
            "Modo de visualización",
            ["Detalle interactivo por clase (Alto vs Bajo)", "Cuadrícula general (14 variables)"],
            horizontal=True,
        )
        if view_mode == "Detalle interactivo por clase (Alto vs Bajo)":
            sel_var = st.selectbox(
                "Selecciona una variable numérica",
                options=ds_info["numeric_columns"],
                index=ds_info["numeric_columns"].index("YM"),
            )
            h = eda["histograms"][sel_var]
            centers = [(h["edges"][i] + h["edges"][i + 1]) / 2 for i in range(len(h["counts_all"]))]
            fig_h = go.Figure()
            fig_h.add_trace(
                go.Bar(
                    x=centers,
                    y=h["counts_class0"],
                    name="Bajo / Estándar (≤26.06 MPa)",
                    marker_color="rgba(37, 99, 235, 0.65)",
                )
            )
            fig_h.add_trace(
                go.Bar(
                    x=centers,
                    y=h["counts_class1"],
                    name="Alto Límite Elástico (>26.06 MPa)",
                    marker_color="rgba(5, 150, 105, 0.68)",
                )
            )
            fig_h.update_layout(
                barmode="overlay",
                title=f"Distribución exacta de {sel_var} sobre 350,120 polímeros",
                xaxis_title=sel_var,
                yaxis_title="Frecuencia",
                height=420,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_h, use_container_width=True)
        else:
            num_cols = ds_info["numeric_columns"]
            rows_n = 5
            cols_n = 3
            fig_grid = make_subplots(rows=rows_n, cols=cols_n, subplot_titles=num_cols)
            for idx, col in enumerate(num_cols):
                r = idx // cols_n + 1
                c = idx % cols_n + 1
                h = eda["histograms"][col]
                centers = [(h["edges"][i] + h["edges"][i + 1]) / 2 for i in range(len(h["counts_all"]))]
                fig_grid.add_trace(
                    go.Bar(x=centers, y=h["counts_all"], marker_color="#0EA5E9", showlegend=False),
                    row=r,
                    col=c,
                )
            fig_grid.update_layout(
                height=1050,
                title="Histogramas de todas las columnas numéricas (350,120 registros)",
                margin=dict(l=25, r=20, t=60, b=25),
            )
            st.plotly_chart(fig_grid, use_container_width=True)

    # Subtab 3: Matriz de Correlación (Cell 10)
    with eda_sub3:
        st.markdown("#### Matriz de Correlación de Variables Numéricas (Celda 10 del Notebook)")
        corr_cols = eda["correlation_matrix"]["columns"]
        corr_vals = np.array(eda["correlation_matrix"]["values"])
        fig_corr = go.Figure(
            data=go.Heatmap(
                z=corr_vals,
                x=corr_cols,
                y=corr_cols,
                colorscale="RdBu_r",
                zmin=-1,
                zmax=1,
                text=np.round(corr_vals, 2),
                texttemplate="%{text:.2f}",
                textfont={"size": 10},
                hovertemplate="<b>%{y} vs %{x}</b><br>Correlación r = %{z:.3f}<extra></extra>",
            )
        )
        fig_corr.update_layout(height=640, margin=dict(l=30, r=20, t=25, b=30))
        st.plotly_chart(fig_corr, use_container_width=True)
        st.info(
            "**Hallazgos clave de correlación con `TS_y`:** "
            "Correlación muy fuerte positiva con **YM** (`r = +0.97`) y **TS_b** (`r = +0.94`), "
            "moderada-fuerte con **Tm** (`r = +0.70`) y **Tg** (`r = +0.63`), y fuerte negativa con **eps_b** (`r = -0.74`), "
            "consistente con la física de polímeros (mayor rigidez y cristalinidad elevan el límite elástico y reducen la ductilidad)."
        )

    # Subtab 4: Boxplots + Puntos por Clase (Cell 9)
    with eda_sub4:
        st.markdown("#### Boxplots con Dispersión de Puntos por Límite Elástico (Celda 9 del Notebook)")
        box_vars = st.multiselect(
            "Variables a comparar",
            options=["Tg", "Tm", "Td", "YM", "TS_y", "TS_b", "eps_b", "perm_O2", "perm_CO2"],
            default=["Tg", "Tm", "Td", "YM", "TS_y"],
        )
        if box_vars:
            b_cols = st.columns(2)
            for idx, col in enumerate(box_vars):
                with b_cols[idx % 2]:
                    fig_b = px.box(
                        sample_df,
                        x="clase_label",
                        y=col,
                        color="clase_label",
                        points="outliers",
                        color_discrete_map={
                            "Bajo / Estándar (≤26.06 MPa)": "#2563EB",
                            "Alto (>26.06 MPa)": "#059669",
                        },
                        title=f"Boxplot de {col} por Límite Elástico",
                    )
                    fig_b.update_layout(
                        showlegend=False,
                        xaxis_title="",
                        height=330,
                        margin=dict(l=15, r=15, t=42, b=20),
                    )
                    st.plotly_chart(fig_b, use_container_width=True)

    # Subtab 5: Pairplot (Cell 8) + Explorador de datos
    with eda_sub5:
        st.markdown("#### Matriz de Dispersión / Pairplot de Variables Físicas Principales (Celda 8 del Notebook)")
        pair_vars = st.multiselect(
            "Selecciona entre 2 y 5 variables para el Pairplot",
            options=["Tg", "Tm", "Td", "YM", "TS_y", "TS_b", "eps_b"],
            default=["Tg", "Tm", "Td", "YM", "TS_y"],
            max_selections=5,
        )
        if len(pair_vars) >= 2:
            fig_splom = px.scatter_matrix(
                sample_df.sample(n=600, random_state=42),
                dimensions=pair_vars,
                color="clase_label",
                color_discrete_map={
                    "Bajo / Estándar (≤26.06 MPa)": "#2563EB",
                    "Alto (>26.06 MPa)": "#059669",
                },
                opacity=0.55,
                title="Pairplot Interactivo por Límite Elástico (muestra estratificada)",
            )
            fig_splom.update_traces(diagonal_visible=True, marker=dict(size=3.5))
            fig_splom.update_layout(height=680, legend=dict(orientation="h", yanchor="bottom", y=1.02))
            st.plotly_chart(fig_splom, use_container_width=True)

        st.markdown("#### Explorador de Muestra Real del Dataset")
        st.dataframe(sample_df.head(50), use_container_width=True)

# ===========================================================================
# TAB 3: EVALUACIÓN Y COMPARACIÓN DE MODELOS (CELLS 12-14 + AUDITORÍA)
# ===========================================================================
with tab_models:
    st.markdown('<div class="section-kicker">Benchmark & Validación Científica</div>', unsafe_allow_html=True)
    st.subheader("Selección del Mejor Modelo y Auditoría de Fuga de Datos")

    st.warning(
        "**Nota metodológica clave (Auditoría de Data Leakage):** En la Celda 12 del notebook original, la variable "
        "`TS_y` (a partir de la cual se define el objetivo `alto_limite_elastico = TS_y > 26.0567`) permaneció dentro "
        "de la matriz de características `X`, produciendo métricas artificiales de `1.0000` en modelos de árboles. "
        "Para esta aplicación en producción, **se eliminó `TS_y` de las entradas** y se reentrenó el modelo ganador "
        "(`HistGradientBoostingClassifier`) sobre los **280,096 registros completos**, logrando un desempeño real y "
        "robusto de **98.36% Accuracy** y **0.9991 ROC AUC** sobre 70,024 registros de prueba."
    )

    bench_mode = st.radio(
        "Selecciona el benchmark a visualizar",
        [
            "Benchmark Producción (Sin fuga de datos — TS_y excluida)",
            "Benchmark Original del Notebook (11 modelos — Celdas 13 y 14)",
        ],
        horizontal=True,
    )

    df_bench = pd.DataFrame(
        eda["clean_benchmark"] if "Sin fuga" in bench_mode else eda["notebook_benchmark"]
    )
    df_bench_disp = df_bench.rename(
        columns={
            "model": "Modelo",
            "accuracy": "Accuracy",
            "precision": "Precision",
            "recall": "Recall",
            "f1_score": "F1-Score",
            "roc_auc": "ROC AUC",
            "train_time_s": "Tiempo (s)",
        }
    )

    col_tb, col_ch = st.columns([1.25, 1.1], gap="large")
    with col_tb:
        st.dataframe(df_bench_disp, use_container_width=True, hide_index=True)
    with col_ch:
        fig_bm = px.bar(
            df_bench_disp.sort_values("F1-Score", ascending=True),
            x="F1-Score",
            y="Modelo",
            orientation="h",
            color="ROC AUC",
            color_continuous_scale="Teal",
            text=df_bench_disp.sort_values("F1-Score", ascending=True)["F1-Score"].map(lambda v: f"{v:.4f}"),
            title="Comparación de F1-Score y ROC AUC",
        )
        fig_bm.update_layout(
            height=380,
            xaxis_range=[max(0.6, float(df_bench_disp["F1-Score"].min()) - 0.05), 1.03],
            margin=dict(l=10, r=35, t=42, b=20),
            yaxis_title="",
        )
        st.plotly_chart(fig_bm, use_container_width=True)

    st.divider()
    st.markdown("#### Evaluación Detallada del Modelo Ganador: `HistGradientBoostingClassifier` (70,024 registros de test)")

    pm1, pm2, pm3, pm4, pm5 = st.columns(5)
    pm1.metric("Accuracy", f"{prod['accuracy']*100:.2f}%")
    pm2.metric("Precision", f"{prod['precision']*100:.2f}%")
    pm3.metric("Recall", f"{prod['recall']*100:.2f}%")
    pm4.metric("F1-Score", f"{prod['f1_score']*100:.2f}%")
    pm5.metric("ROC AUC", f"{prod['roc_auc']:.5f}")

    c_cm, c_roc, c_fi = st.columns([1.0, 1.05, 1.15], gap="medium")

    with c_cm:
        cm = np.array(prod["confusion_matrix"])
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm,
                x=["Pred: Bajo (0)", "Pred: Alto (1)"],
                y=["Real: Bajo (0)", "Real: Alto (1)"],
                colorscale="Blues",
                text=[[f"{v:,}" for v in row] for row in cm],
                texttemplate="<b>%{text}</b>",
                textfont={"size": 15},
                showscale=False,
            )
        )
        fig_cm.update_layout(
            title="Matriz de Confusión (Test)",
            height=340,
            margin=dict(l=20, r=15, t=45, b=25),
            yaxis_autorange="reversed",
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    with c_roc:
        roc = prod["roc_curve"]
        fig_roc = go.Figure()
        fig_roc.add_trace(
            go.Scatter(
                x=roc["fpr"],
                y=roc["tpr"],
                mode="lines",
                name=f"HGB (AUC = {prod['roc_auc']:.4f})",
                line=dict(color="#0F766E", width=3),
                fill="tozeroy",
                fillcolor="rgba(15, 118, 110, 0.12)",
            )
        )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Azar (AUC = 0.50)",
                line=dict(color="#94A3B8", dash="dash"),
            )
        )
        fig_roc.update_layout(
            title="Curva ROC (70,024 registros)",
            xaxis_title="Tasa de Falsos Positivos (FPR)",
            yaxis_title="Tasa de Verdaderos Positivos (TPR)",
            height=340,
            margin=dict(l=20, r=15, t=45, b=35),
            legend=dict(x=0.38, y=0.08),
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    with c_fi:
        df_fi = pd.DataFrame(prod["feature_importance"][:10][::-1])
        fig_fi = px.bar(
            df_fi,
            x="auc_drop",
            y="feature",
            orientation="h",
            color_discrete_sequence=["#0F766E"],
            text=df_fi["relative_pct"].map(lambda p: f"{p:.1f}%"),
            title="Importancia por Permutación (Caída de AUC)",
        )
        fig_fi.update_layout(
            height=340,
            xaxis_title="Reducción de ROC AUC",
            yaxis_title="",
            margin=dict(l=15, r=35, t=45, b=35),
        )
        st.plotly_chart(fig_fi, use_container_width=True)

# ===========================================================================
# TAB 4: ASISTENTE CONVERSACIONAL GROQCLOUD
# ===========================================================================
with tab_chat:
    st.markdown('<div class="section-kicker">Soporte Científico y Técnico</div>', unsafe_allow_html=True)
    st.subheader(f"Asistente IA en GroqCloud (`{st.session_state['groq_selected_model']}`)")
    st.caption(
        "Resuelve cualquier duda sobre la aplicación, el análisis exploratorio, el modelo de Machine Learning "
        "o la última predicción que realizaste en el simulador."
    )

    # Preguntas rápidas sugeridas
    sugg_cols = st.columns(4)
    suggestions = [
        "¿Por qué se eligió HistGradientBoosting y qué métricas reales tiene?",
        "Explícame la última predicción que realicé y su probabilidad",
        "¿Qué variables físicas influyen más en el límite elástico de los PHA?",
        "¿Qué halló la auditoría de fuga de datos respecto al notebook original?",
    ]
    quick_prompt = None
    for idx, q in enumerate(suggestions):
        with sugg_cols[idx]:
            if st.button(q, key=f"sugg_{idx}", use_container_width=True):
                quick_prompt = q

    if st.button("🗑️ Limpiar conversación", key="clear_chat"):
        st.session_state["chat_messages"] = []
        st.rerun()

    # Mostrar historial de chat
    if not st.session_state["chat_messages"]:
        with st.chat_message("assistant"):
            st.markdown(
                "Hola 👋 Soy tu asistente técnico conectado a **GroqCloud**. Puedes preguntarme sobre el dataset de "
                "**350,120 copolímeros PHA**, el EDA del notebook, la arquitectura de **HistGradientBoostingClassifier**, "
                "o analizar cualquier predicción que hayas ejecutado en la pestaña **Predicción & Análisis IA**."
            )

    for msg in st.session_state["chat_messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_query = st.chat_input("Escribe tu pregunta sobre la app, el EDA o el modelo ML...")
    active_query = quick_prompt or user_query

    if active_query:
        st.session_state["chat_messages"].append({"role": "user", "content": active_query})
        with st.chat_message("user"):
            st.markdown(active_query)

        with st.chat_message("assistant"):
            if not st.session_state["groq_api_key"]:
                reply = (
                    "Para responder con el agente de GroqCloud, ingresa tu **Groq API Key** "
                    "en el panel izquierdo (**Agente GroqCloud**)."
                )
                st.warning(reply)
            else:
                sys_prompt = build_system_prompt(eda, latest_prediction=st.session_state.get("latest_prediction"))
                history_window = st.session_state["chat_messages"][-8:]
                api_messages = [{"role": "system", "content": sys_prompt}] + history_window
                with st.spinner(f"Consultando {st.session_state['groq_selected_model']}..."):
                    ok, reply = call_groq_chat(
                        api_key=st.session_state["groq_api_key"],
                        model=st.session_state["groq_selected_model"],
                        messages=api_messages,
                        temperature=0.35,
                        max_tokens=900,
                    )
                if ok:
                    st.markdown(reply)
                else:
                    st.error(reply)
            st.session_state["chat_messages"].append({"role": "assistant", "content": reply})
