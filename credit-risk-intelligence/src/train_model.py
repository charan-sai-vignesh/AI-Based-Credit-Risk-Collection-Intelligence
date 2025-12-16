import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, precision_recall_curve, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier


TARGET_ALIASES = {"default.payment.next.month", "default payment next month"}


def resolve_data_path(provided: str | None) -> Path:
    if provided:
        path = Path(provided)
        if path.exists():
            return path
        raise FileNotFoundError(f"Data path not found: {provided}")
    root = Path(__file__).resolve().parents[1]
    candidates = [
        root / "data" / "UCI_Credit_Card.csv",
        root / "data" / "default of credit card clients.xls",
        root.parent / "default of credit card clients.xls",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError("No data file found; expected CSV or XLS in data/.")


def load_data(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".xls", ".xlsx"}:
        df = pd.read_excel(path, header=1)
    else:
        df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    for alias in TARGET_ALIASES:
        if alias in df.columns:
            df = df.rename(columns={alias: "target"})
            break
    if "target" not in df.columns:
        raise ValueError("Target column not found; expected default payment next month.")
    return df


def build_preprocessor(feature_names: List[str]) -> ColumnTransformer:
    numeric_pipe = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    return ColumnTransformer(transformers=[("num", numeric_pipe, feature_names)], remainder="drop")


def train_models(
    X_train: pd.DataFrame, y_train: pd.Series, feature_names: List[str]
) -> Dict[str, Pipeline]:
    preprocessor = build_preprocessor(feature_names)
    log_reg = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )
    hgb = Pipeline(
        steps=[
            ("prep", preprocessor),
            (
                "model",
                HistGradientBoostingClassifier(
                    max_depth=6, learning_rate=0.05, max_iter=500, class_weight="balanced"
                ),
            ),
        ]
    )
    models = {"log_reg": log_reg, "hgb": hgb}
    for m in models.values():
        m.fit(X_train, y_train)
    return models


def evaluate(model: Pipeline, X_val: pd.DataFrame, y_val: pd.Series) -> Dict[str, float]:
    proba = model.predict_proba(X_val)[:, 1]
    auc = roc_auc_score(y_val, proba)
    brier = brier_score_loss(y_val, proba)
    precision, recall, _ = precision_recall_curve(y_val, proba)
    pr_auc = np.trapz(precision, recall)
    return {"roc_auc": float(auc), "brier": float(brier), "pr_auc": float(pr_auc)}


def pick_best_model(models: Dict[str, Pipeline], X_val: pd.DataFrame, y_val: pd.Series) -> Tuple[str, Pipeline, Dict[str, float]]:
    metrics: Dict[str, Dict[str, float]] = {}
    best_name, best_model, best_auc = None, None, -1.0
    for name, model in models.items():
        m = evaluate(model, X_val, y_val)
        metrics[name] = m
        if m["roc_auc"] > best_auc:
            best_auc = m["roc_auc"]
            best_model = model
            best_name = name
    if best_model is None or best_name is None:
        raise RuntimeError("No model selected.")
    return best_name, best_model, metrics


def save_background(preprocessor: ColumnTransformer, X_train: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sample = X_train.sample(min(len(X_train), 500), random_state=42)
    background = preprocessor.transform(sample)
    joblib.dump({"background": background, "feature_names": preprocessor.get_feature_names_out()}, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=str, default=None)
    parser.add_argument("--model-out", type=str, default="artifacts/model.joblib")
    parser.add_argument("--metrics-out", type=str, default="artifacts/metrics.json")
    parser.add_argument("--background-out", type=str, default="artifacts/background.joblib")
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args()

    data_path = resolve_data_path(args.data_path)
    df = load_data(data_path)
    feature_names = [c for c in df.columns if c != "target"]
    X = df[feature_names]
    y = df["target"]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=42
    )

    models = train_models(X_train, y_train, feature_names)
    best_name, best_model, metrics = pick_best_model(models, X_val, y_val)

    model_out = Path(args.model_out)
    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": best_model, "feature_names": feature_names}, model_out)

    metrics_out = Path(args.metrics_out)
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_payload = {"chosen_model": best_name, "per_model": metrics}
    metrics_out.write_text(json.dumps(metrics_payload, indent=2))

    prep = best_model.named_steps["prep"]
    save_background(prep, X_train, Path(args.background_out))

    print(f"Saved model: {model_out}")
    print(f"Metrics: {metrics_out}")
    print(f"Background: {args.background_out}")


if __name__ == "__main__":
    main()

