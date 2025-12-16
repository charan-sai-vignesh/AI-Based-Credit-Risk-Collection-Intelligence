# Credit Risk Intelligence

Minimal setup for training and serving a credit default risk model on the UCI dataset.

## Data
- Expected file: `data/UCI_Credit_Card.csv` (standard UCI credit card default dataset). If you only have `default of credit card clients.xls`, place it in `data/` and keep the name; the loader handles CSV or XLS.
- Target column: `default.payment.next.month` (alias `default payment next month`).

## Environment
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Train
```bash
python -m src.train_model --data-path data/UCI_Credit_Card.csv --model-out artifacts/model.joblib --metrics-out artifacts/metrics.json --background-out artifacts/background.joblib
```
Flags are optional; defaults point to the same locations. The script picks the best model (logistic or histogram gradient boosting) by ROC-AUC and writes metrics.

## Quick steps (Streamlit)
1) Activate env
```bash
cd credit-risk-intelligence
.venv\Scripts\activate
```
2) Launch dashboard
```bash
streamlit run dashboard/app.py
```
3) In the browser (default http://localhost:8501):
- Upload your CSV with the same feature columns used in training (no target), or
- Use manual entry for a single record.
You will see score, top factors, and recommended strategy.

## Serve API (optional)
If you need programmatic scoring:
```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```
POST `/score` with all feature fields (including `ID`, excluding the target) to get `score`, `risk_bucket`, `top_factors`, and `strategy`.

