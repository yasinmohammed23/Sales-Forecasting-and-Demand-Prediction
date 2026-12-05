# Milestone 4 - MLOps, Deployment and Monitoring
Rossmann daily sales forecasting (Project 5). Builds on Milestones 1-3 and serves the Milestone 3 model.

```
src/        config, features, train (MLflow), model_io, forecast, store, monitoring, retrain
app/        api.py (FastAPI)   dashboard.py (Streamlit)
scripts/    import_champion.py  batch_predict.py  generate_report.py  make_demo_data.py
tests/      pytest suite (feature parity, no-leakage, API flow, PSI)
docs/       MONITORING_SETUP.md
Dockerfile, docker-compose.yml, .github/workflows/ci.yml
```

## Quick start
```bash
pip install -r requirements.txt
# 1) put your Milestone 2 export in data/  (or in <repo>/data/processed/, it is found there too):
#    rossmann_milestone2_features.csv
#    (no data yet? `python scripts/make_demo_data.py` creates SYNTHETIC demo data - numbers are meaningless)

# 2a) use the model you saved in Milestone 3 ...
python scripts/import_champion.py        # finds <repo>/data/processed/final_sales_model.pkl, or add --pkl path
# 2b) ... or retrain it here with the Milestone 3 XGBoost hyper-parameters (logged to MLflow)
python -m src.train

uvicorn app.api:app --port 8000          # API docs: http://localhost:8000/docs
streamlit run app/dashboard.py           # dashboard
mlflow ui --backend-store-uri sqlite:///mlflow.db   # experiments + model registry
python -m src.monitoring                 # monitoring check
python -m src.retrain                    # retrain if a trigger fires
python scripts/generate_report.py        # writes reports/MLOps_Report.docx from the real run results
python -m pytest -q tests
```

## API
| Endpoint | Purpose |
|---|---|
| `POST /predict` | real-time day-ahead forecast for one date |
| `POST /forecast` | batch multi-day forecast (1-30 days, optional promo plan) |
| `POST /actuals` | feed back real sales (keeps lags fresh, powers monitoring) |
| `GET /health`, `GET /model-info` | status, model version, metrics |

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"date":"2015-08-01","open_stores":1100,"open_promo_stores":0}'
curl -X POST localhost:8000/forecast -H "Content-Type: application/json" -d '{"horizon":7}'
```
Set `API_KEY` to require an `X-API-Key` header.

## How the model is served
The Milestone 3 model is a day-ahead model: it needs the previous 30 days of total sales (lags / rolling stats) plus the
planned number of open stores and stores on promotion. `/predict` therefore needs actuals up to the day before the
requested date; `/forecast` rolls forward recursively (predictions become lags), so accuracy drops with the horizon.
Serving and training share `src/features.py`; a test checks that both produce identical features.

## Docker
`python -m src.train` once, then `docker compose up --build` (API 8000, dashboard 8501, MLflow 5000, daily scheduler).
