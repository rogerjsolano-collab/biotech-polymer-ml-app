"""
Motor de inferencia portable para HistGradientBoostingClassifier.
Ejecuta predicciones exactas (diferencia máx. ~1e-7 vs scikit-learn) usando únicamente NumPy,
garantizando 100% compatibilidad entre Python local y GitHub Pages (stlite/Pyodide).
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

FEATURE_METADATA: Dict[str, Dict[str, str]] = {
    "comp": {
        "label": "Composición molar (comp)",
        "unit": "fracción (0–0.9)",
        "group": "Mecánicas y Composición",
        "desc": "Fracción molar del segundo comonómero en el copolímero PHA.",
    },
    "YM": {
        "label": "Módulo de Young (YM)",
        "unit": "MPa",
        "group": "Mecánicas y Composición",
        "desc": "Rigidez elástica del polímero; principal predictor del límite elástico.",
    },
    "TS_b": {
        "label": "Resistencia en rotura (TS_b)",
        "unit": "MPa",
        "group": "Mecánicas y Composición",
        "desc": "Esfuerzo máximo de tracción soportado antes de la fractura.",
    },
    "eps_b": {
        "label": "Elongación a la rotura (eps_b)",
        "unit": "%",
        "group": "Mecánicas y Composición",
        "desc": "Deformación porcentual máxima antes de romperse (ductilidad).",
    },
    "Tg": {
        "label": "Transición vítrea (Tg)",
        "unit": "K",
        "group": "Propiedades Térmicas",
        "desc": "Temperatura a la cual el polímero pasa de estado rígido/vítreo a gomoso.",
    },
    "Tm": {
        "label": "Temperatura de fusión (Tm)",
        "unit": "K",
        "group": "Propiedades Térmicas",
        "desc": "Temperatura de fusión de los dominios cristalinos del polímero.",
    },
    "Td": {
        "label": "Descomposición térmica (Td)",
        "unit": "K",
        "group": "Propiedades Térmicas",
        "desc": "Temperatura de degradación térmica del material.",
    },
    "perm_O2": {
        "label": "Permeabilidad O₂ (perm_O2)",
        "unit": "Barrer",
        "group": "Permeabilidad a Gases",
        "desc": "Permeabilidad del polímero frente al oxígeno.",
    },
    "perm_CO2": {
        "label": "Permeabilidad CO₂ (perm_CO2)",
        "unit": "Barrer",
        "group": "Permeabilidad a Gases",
        "desc": "Permeabilidad del polímero frente al dióxido de carbono.",
    },
    "perm_He": {
        "label": "Permeabilidad He (perm_He)",
        "unit": "Barrer",
        "group": "Permeabilidad a Gases",
        "desc": "Permeabilidad frente al helio.",
    },
    "perm_N2": {
        "label": "Permeabilidad N₂ (perm_N2)",
        "unit": "Barrer",
        "group": "Permeabilidad a Gases",
        "desc": "Permeabilidad frente al nitrógeno.",
    },
    "perm_CH4": {
        "label": "Permeabilidad CH₄ (perm_CH4)",
        "unit": "Barrer",
        "group": "Permeabilidad a Gases",
        "desc": "Permeabilidad frente al metano.",
    },
    "perm_H2": {
        "label": "Permeabilidad H₂ (perm_H2)",
        "unit": "Barrer",
        "group": "Permeabilidad a Gases",
        "desc": "Permeabilidad frente al hidrógeno.",
    },
}


class PortableHGBModel:
    """Ejecuta el ensamble HistGradientBoostingClassifier exportado a JSON comprimido."""

    def __init__(self, payload: dict):
        self.payload = payload
        self.feature_cols: List[str] = payload["feature_cols"]
        self.threshold_tsy: float = float(payload["threshold_tsy_median"])
        self.baseline: float = float(payload["baseline"])
        self.trees: List[dict] = payload["trees"]
        self.feature_stats: Dict[str, dict] = payload["feature_stats"]

    @classmethod
    def load(cls, path: Path | str) -> "PortableHGBModel":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            payload = json.load(f)
        return cls(payload)

    def _raw_margin(self, x_vec: np.ndarray) -> float:
        raw = self.baseline
        for tree in self.trees:
            feat = tree["feat"]
            thresh = tree["thresh"]
            val = tree["val"]
            left = tree["left"]
            right = tree["right"]
            leaf = tree["leaf"]
            node = 0
            while not leaf[node]:
                if x_vec[feat[node]] <= thresh[node]:
                    node = left[node]
                else:
                    node = right[node]
            raw += val[node]
        return float(raw)

    def predict_one(self, inputs: Dict[str, float]) -> dict:
        x_vec = np.array([float(inputs[c]) for c in self.feature_cols], dtype=np.float64)
        margin = self._raw_margin(x_vec)
        prob_high = float(1.0 / (1.0 + np.exp(-np.clip(margin, -50.0, 50.0))))
        prob_low = 1.0 - prob_high
        pred_class = 1 if prob_high >= 0.5 else 0

        # Confianza y distancia al umbral de decisión (0.50)
        distance = abs(prob_high - 0.5) * 2.0  # 0.0 (frontera) -> 1.0 (certeza total)
        if distance >= 0.85:
            confidence_label = "Muy Alta"
        elif distance >= 0.60:
            confidence_label = "Alta"
        elif distance >= 0.25:
            confidence_label = "Moderada"
        else:
            confidence_label = "Baja (Zona Frontera)"

        # Análisis de sensibilidad local: cuánto cambia P(Alto) cuando cada variable
        # pasa de la mediana del dataset al valor ingresado por el usuario.
        contributions: List[Tuple[str, float, float, float]] = []
        for idx, col in enumerate(self.feature_cols):
            median_val = float(self.feature_stats[col]["median"])
            x_cf = x_vec.copy()
            x_cf[idx] = median_val
            cf_margin = self._raw_margin(x_cf)
            cf_prob = float(1.0 / (1.0 + np.exp(-np.clip(cf_margin, -50.0, 50.0))))
            delta_prob = prob_high - cf_prob
            contributions.append((col, delta_prob, float(inputs[col]), median_val))

        contributions.sort(key=lambda item: abs(item[1]), reverse=True)

        # Posición relativa (z-score aproximado vs media/std del dataset)
        z_scores = {}
        for col in self.feature_cols:
            st_info = self.feature_stats[col]
            std = float(st_info["std"]) or 1.0
            z_scores[col] = round((float(inputs[col]) - float(st_info["mean"])) / std, 2)

        return {
            "predicted_class": pred_class,
            "predicted_label": (
                "Alto Límite Elástico (TS_y > 26.06 MPa)"
                if pred_class == 1
                else "Límite Elástico Bajo / Estándar (TS_y ≤ 26.06 MPa)"
            ),
            "prob_high": prob_high,
            "prob_low": prob_low,
            "raw_margin": margin,
            "confidence_score": distance,
            "confidence_label": confidence_label,
            "contributions": [
                {
                    "feature": col,
                    "label": FEATURE_METADATA[col]["label"],
                    "delta_prob": round(delta, 4),
                    "user_value": round(uval, 4),
                    "dataset_median": round(mval, 4),
                    "z_score": z_scores[col],
                }
                for col, delta, uval, mval in contributions
            ],
        }
