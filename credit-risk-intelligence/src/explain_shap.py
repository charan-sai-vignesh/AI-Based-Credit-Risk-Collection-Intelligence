from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import shap


def load_artifacts(
    model_path: str = "artifacts/model.joblib", background_path: str = "artifacts/background.joblib"
) -> Tuple[object, np.ndarray, List[str]]:
    model_obj = joblib.load(model_path)
    model = model_obj["model"]
    feature_names = model_obj["feature_names"]
    if Path(background_path).exists():
        bg_obj = joblib.load(background_path)
        background = bg_obj["background"]
        bg_features = list(bg_obj["feature_names"])
        if len(bg_features) == len(feature_names):
            return model, background, feature_names
    raise FileNotFoundError("Background file missing; rerun training to create it.")


def build_explainer(model: object, background: np.ndarray):
    base_model = None
    try:
        base_model = model.named_steps["model"]
    except Exception:
        base_model = model
    explainer = shap.Explainer(base_model, background)
    return explainer


def explain_instance(
    model, explainer, feature_names: List[str], payload: Dict[str, float], top_k: int = 5
) -> List[Dict[str, float]]:
    import pandas as pd

    row = pd.DataFrame([payload], columns=feature_names)
    transformed = model.named_steps["prep"].transform(row)
    try:
        shap_values = explainer(transformed, check_additivity=False)
    except TypeError:
        shap_values = explainer(transformed)
    if hasattr(shap_values, "values"):
        values = shap_values.values[0]
    else:
        values = np.array(shap_values)[0]
    pairs = list(zip(feature_names, values))
    pairs.sort(key=lambda x: abs(x[1]), reverse=True)
    return [{"feature": name, "shap_value": float(val)} for name, val in pairs[:top_k]]

