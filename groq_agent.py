"""
Cliente dual para la API de GroqCloud (compatible con OpenAI Chat Completions).
Funciona tanto en ejecución local (Python estándar / urllib) como en GitHub Pages
(stlite / Pyodide dentro de un Web Worker mediante XMLHttpRequest).
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from typing import Dict, List, Optional, Tuple

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
RECOMMENDED_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
]


def is_pyodide() -> bool:
    return sys.platform == "emscripten" or "pyodide" in sys.modules


def _http_request(
    method: str,
    url: str,
    api_key: str,
    payload: Optional[dict] = None,
    timeout_s: int = 45,
) -> Tuple[int, str]:
    headers = {
        "Authorization": f"Bearer {api_key.strip()}",
        "Content-Type": "application/json",
    }

    if is_pyodide():
        # En stlite el código Python corre dentro de un Web Worker, donde
        # XMLHttpRequest síncrono es totalmente soportado y directo con CORS.
        import js  # type: ignore

        xhr = js.XMLHttpRequest.new()
        xhr.open(method, url, False)
        for k, v in headers.items():
            xhr.setRequestHeader(k, v)
        body = json.dumps(payload) if payload is not None else None
        xhr.send(body)
        return int(xhr.status), str(xhr.responseText)

    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers = dict(headers)
    req_headers["User-Agent"] = "BioPolymer-ML-Studio/1.0 (GroqCloud Client)"
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return int(resp.status), resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        return int(exc.code), err_body
    except Exception as exc:
        return 0, str(exc)


def list_groq_models(api_key: str) -> Tuple[bool, List[str], str]:
    """Consulta los modelos de chat disponibles en la cuenta de GroqCloud."""
    if not api_key or not api_key.strip():
        return False, RECOMMENDED_MODELS, "Ingresa tu API Key de GroqCloud."
    status, body = _http_request("GET", f"{GROQ_BASE_URL}/models", api_key)
    if status != 200:
        return False, RECOMMENDED_MODELS, f"Error HTTP {status}: {body[:260]}"
    try:
        data = json.loads(body).get("data", [])
        exclude_terms = ("whisper", "guard", "orpheus", "safeguard", "tts")
        models = sorted(
            [
                m["id"]
                for m in data
                if m.get("id") and not any(t in m["id"].lower() for t in exclude_terms)
            ]
        )
        if DEFAULT_GROQ_MODEL in models:
            models.remove(DEFAULT_GROQ_MODEL)
            models.insert(0, DEFAULT_GROQ_MODEL)
        return True, models or RECOMMENDED_MODELS, f"Conexión verificada ({len(models)} modelos LLM disponibles)."
    except Exception as exc:
        return False, RECOMMENDED_MODELS, f"No se pudo interpretar la respuesta: {exc}"


def call_groq_chat(
    api_key: str,
    model: str,
    messages: List[Dict[str, str]],
    temperature: float = 0.35,
    max_tokens: int = 900,
) -> Tuple[bool, str]:
    """Envía una solicitud de chat a GroqCloud y retorna (ok, contenido_o_error)."""
    if not api_key or not api_key.strip():
        return (
            False,
            "Configura tu **Groq API Key** en la barra lateral para activar las respuestas del agente IA.",
        )

    payload = {
        "model": model or DEFAULT_GROQ_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    status, body = _http_request("POST", f"{GROQ_BASE_URL}/chat/completions", api_key, payload)
    if status != 200:
        try:
            err_msg = json.loads(body).get("error", {}).get("message", body[:300])
        except Exception:
            err_msg = body[:300]
        return False, f"Error al consultar GroqCloud (HTTP {status}): {err_msg}"

    try:
        parsed = json.loads(body)
        content = parsed["choices"][0]["message"]["content"]
        return True, content.strip()
    except Exception as exc:
        return False, f"Respuesta inesperada de GroqCloud: {exc}"


def build_system_prompt(eda_summary: dict, latest_prediction: Optional[dict] = None) -> str:
    """Construye el prompt de sistema con el conocimiento completo del dataset, EDA y modelo."""
    info = eda_summary["dataset_info"]
    prod = eda_summary["production_model"]
    top_feats = ", ".join(
        f"{x['feature']} ({x['relative_pct']}%)" for x in prod["feature_importance"][:6]
    )

    base = (
        "Eres el Agente Científico de IA de BioPolymer ML Studio, especialista en ciencia de materiales "
        "poliméricos (copolímeros biodegradables PHA), análisis exploratorio de datos (EDA) y Machine Learning. "
        "Responde siempre en español claro, preciso, técnico pero accesible, con estructura concisa y sin relleno.\n\n"
        "CONTEXTO DE LA APLICACIÓN Y MODELO:\n"
        f"- Dataset: {info['rows']:,} copolímeros PHA con {info['columns']} variables (14 numéricas, 5 categóricas/químicas), "
        f"{info['duplicates']} duplicados y {info['nulls']} valores nulos.\n"
        f"- Variable objetivo: `alto_limite_elastico` (binaria 50%/50%): 1 si TS_y > {info['target_threshold_TS_y']:.2f} MPa "
        "(Alto Límite Elástico), 0 si TS_y <= 26.06 MPa (Bajo / Estándar).\n"
        "- Modelo en producción: HistGradientBoostingClassifier (modelo #1 del notebook), entrenado sobre "
        f"{prod['train_rows']:,} registros y evaluado en {prod['test_rows']:,} registros de prueba.\n"
        "- Corrección metodológica clave: en el notebook original `TS_y` permanecía dentro de X causando fuga de datos "
        "(100% artificial). En producción se excluyó `TS_y` y se usan las 13 propiedades físicas, térmicas y de permeabilidad.\n"
        f"- Métricas reales sin fuga (test 70,024): Accuracy={prod['accuracy']*100:.2f}%, "
        f"Precision={prod['precision']*100:.2f}%, Recall={prod['recall']*100:.2f}%, "
        f"F1={prod['f1_score']*100:.2f}%, ROC AUC={prod['roc_auc']:.4f}.\n"
        f"- Variables más influyentes (importancia por permutación): {top_feats}.\n"
        "- Correlaciones clave con TS_y: YM (+0.97), TS_b (+0.94), eps_b (-0.74), Tm (+0.70), Tg (+0.63).\n"
    )

    if latest_prediction:
        inp = latest_prediction["inputs"]
        res = latest_prediction["result"]
        top_drivers = "; ".join(
            f"{c['feature']}={c['user_value']} (mediana={c['dataset_median']}, impacto {c['delta_prob']:+.1%})"
            for c in res["contributions"][:5]
        )
        base += (
            "\nÚLTIMA PREDICCIÓN REALIZADA POR EL USUARIO EN EL FORMULARIO:\n"
            f"- Datos de entrada: {json.dumps(inp, ensure_ascii=False)}\n"
            f"- Clase predicha: {res['predicted_label']} (clase={res['predicted_class']})\n"
            f"- Probabilidad Alto Límite Elástico: {res['prob_high']*100:.2f}% | "
            f"Probabilidad Bajo/Estándar: {res['prob_low']*100:.2f}%\n"
            f"- Nivel de certeza: {res['confidence_label']}\n"
            f"- Principales factores locales de esta predicción: {top_drivers}\n"
        )
    return base


def generate_prediction_commentary(
    api_key: str,
    model: str,
    eda_summary: dict,
    inputs: Dict[str, float],
    result: dict,
) -> Tuple[bool, str]:
    """Captura entradas + predicción + probabilidad y solicita análisis interpretativo a Groq."""
    latest = {"inputs": inputs, "result": result}
    sys_prompt = build_system_prompt(eda_summary, latest_prediction=latest)

    user_prompt = (
        "El usuario acaba de enviar los datos de un polímero al formulario del modelo ML. "
        "Analiza los valores ingresados y el resultado predicho y entrega un reporte claro y accionable en 4 bloques breves:\n"
        "1. **Interpretación del resultado y probabilidad**: explica qué significa la clase predicha y qué tan sólida "
        "o cercana a la frontera de decisión (50%) es la probabilidad obtenida.\n"
        "2. **Factores físicos determinantes**: explica cuáles de las propiedades ingresadas (especialmente YM, TS_b, "
        "eps_b, Tg, Tm, Td o permeabilidades) impulsaron esta predicción y cómo se comparan con la mediana del dataset.\n"
        "3. **Alcance y confiabilidad**: señala si algún valor ingresado es atípico o si el caso está en zona de transición "
        "donde conviene validación experimental de laboratorio.\n"
        "4. **Recomendación práctica**: sugiere 1–2 ajustes concretos de propiedades si se buscara reforzar o modificar "
        "el desempeño mecánico del polímero."
    )

    return call_groq_chat(
        api_key=api_key,
        model=model,
        messages=[
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.3,
        max_tokens=850,
    )


def get_initial_api_key() -> str:
    """Obtiene la API Key desde variables de entorno (uso local); nunca se incrusta en código público."""
    return os.environ.get("GROQ_API_KEY", "").strip()
