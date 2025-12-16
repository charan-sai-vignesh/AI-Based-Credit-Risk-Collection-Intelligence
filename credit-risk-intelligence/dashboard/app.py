import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# Ensure project root on path when running via `streamlit run dashboard/app.py`
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.explain_shap import build_explainer, explain_instance, load_artifacts
from src.strategy import recommend_strategy


@st.cache_resource(show_spinner=False)
def load_model_bundle():
    model, background, feature_names = load_artifacts()
    explainer = build_explainer(model, background)
    return model, explainer, feature_names


def score_rows(df: pd.DataFrame, model, feature_names):
    df = df[feature_names]
    proba = model.predict_proba(df)[:, 1]
    return proba


def main():
    st.title("Credit Risk & Collection Intelligence")
    model, explainer, feature_names = load_model_bundle()
    st.write("Upload borrower data to get scores, top factors, and strategy suggestions.")

    uploaded = st.file_uploader("CSV with borrower records", type=["csv"])
    single_input = st.checkbox("Score a single record manually", value=not uploaded)

    if uploaded:
        df = pd.read_csv(uploaded)
        missing = [f for f in feature_names if f not in df.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
            return
        scores = score_rows(df, model, feature_names)
        df_out = df.copy()
        df_out["score"] = scores
        df_out["risk_bucket"] = [recommend_strategy(s, [])["risk_bucket"] for s in scores]
        st.dataframe(df_out.head(50))
        st.download_button("Download scored CSV", df_out.to_csv(index=False), file_name="scored.csv")

    if single_input:
        st.subheader("Manual entry")
        values = {}
        cols = st.columns(3)
        for idx, feat in enumerate(feature_names):
            with cols[idx % 3]:
                values[feat] = st.number_input(feat, value=0.0)
        if st.button("Score record"):
            score = float(model.predict_proba(pd.DataFrame([values], columns=feature_names))[0, 1])
            factors = explain_instance(model, explainer, feature_names, values, top_k=5)
            strat = recommend_strategy(score, factors)
            st.metric("Score", f"{score:.3f}")
            st.write("Top factors", factors)
            st.write("Strategy", strat)

    metrics_path = Path("artifacts/metrics.json")
    if metrics_path.exists():
        st.subheader("Model metrics")
        st.json(json.loads(metrics_path.read_text()))


if __name__ == "__main__":
    main()

