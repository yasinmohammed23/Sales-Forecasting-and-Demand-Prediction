"""FastAPI service: real-time (single day) and batch (multi-day) sales forecasts.

Run:  uvicorn app.api:app --host 0.0.0.0 --port 8000      (docs at /docs)
"""
from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager
from datetime import date as Date
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field, model_validator

from src import store
from src.config import MIN_HISTORY_DAYS, TARGET
from src.forecast import predict_day_ahead, recursive_forecast
from src.model_io import ModelService

API_KEY = os.getenv("API_KEY", "")          # optional: set to require the X-API-Key header
MAX_STORES = 5000                           # sanity limit on store counts

svc = ModelService()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        svc.load()
    except Exception as exc:                 # keep the API up; /health reports the problem
        print("Model could not be loaded:", exc)
    yield


app = FastAPI(title="Rossmann Sales Forecasting API", version="1.0.0", lifespan=lifespan,
              description="Day-ahead and multi-day forecasts of total daily sales (Milestone 4).")


def check_key(x_api_key: Optional[str] = Header(default=None)):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header.")


class PlannedDay(BaseModel):
    date: Date
    open_stores: float = Field(ge=0, le=MAX_STORES, description="Planned number of open stores")
    open_promo_stores: float = Field(ge=0, le=MAX_STORES, description="Planned number of open stores running a promotion")

    @model_validator(mode="after")
    def _promo_le_open(self):
        if self.open_promo_stores > self.open_stores:
            raise ValueError("open_promo_stores cannot exceed open_stores")
        return self


class ForecastRequest(BaseModel):
    horizon: int = Field(default=7, ge=1, le=30, description="Days to forecast after the last actual")
    plan: list[PlannedDay] = Field(default_factory=list, description="Optional planned inputs per date")


class ActualDay(PlannedDay):
    total_sales: float = Field(ge=0)


@app.get("/health")
def health():
    ok = svc.model is not None
    try:
        h = store.read_history()
        hist = {"days": int(len(h)), "ends": str(h["Date"].max().date())}
    except Exception as exc:
        hist = {"error": str(exc)}
    return {"status": "ok" if ok else "model_not_loaded", "model_version": svc.version if ok else None, "history": hist}


@app.get("/model-info", dependencies=[Depends(check_key)])
def model_info():
    svc.reload_if_changed()
    m = svc.meta
    return {k: m.get(k) for k in ["model_name", "model_version", "trained_through", "n_training_days", "features",
                                  "task", "validation_metrics", "test_metrics", "naive_test_metrics"]}


@app.post("/predict", dependencies=[Depends(check_key)])
def predict(day: PlannedDay):
    """Real-time day-ahead forecast. Needs actual sales up to the day before `day.date`."""
    svc.reload_if_changed()
    history = store.read_history()
    try:
        y_hat = predict_day_ahead(svc, history, day.date, day.open_stores, day.open_promo_stores)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    horizon = max(1, (pd.Timestamp(day.date) - history["Date"].max()).days)
    store.log_predictions([{"target_date": day.date, "horizon": horizon, "prediction": y_hat,
                            "model_version": svc.version, "open_stores": day.open_stores,
                            "open_promo_stores": day.open_promo_stores}])
    return {"date": str(day.date), "predicted_total_sales": round(y_hat, 2), "model_version": svc.version}


@app.post("/forecast", dependencies=[Depends(check_key)])
def forecast(req: ForecastRequest):
    """Batch multi-day forecast (recursive). Day 1 = true day-ahead; later days are less certain."""
    svc.reload_if_changed()
    history = store.read_history()
    if len(history) < MIN_HISTORY_DAYS:
        raise HTTPException(status_code=409, detail=f"Need >= {MIN_HISTORY_DAYS} days of history.")
    plan = {pd.Timestamp(p.date): (p.open_stores, p.open_promo_stores) for p in req.plan}
    out = recursive_forecast(svc, history, req.horizon, plan)
    store.log_predictions([{"target_date": r.date.date(), "horizon": r.horizon, "prediction": r.prediction,
                            "model_version": svc.version, "open_stores": r.open_stores,
                            "open_promo_stores": r.open_promo_stores} for r in out.itertuples()])
    return {"model_version": svc.version, "last_actual": str(history["Date"].max().date()),
            "forecast": [{"date": str(r.date.date()), "horizon": int(r.horizon), "predicted_total_sales": round(r.prediction, 2),
                          "open_stores": r.open_stores, "open_promo_stores": r.open_promo_stores} for r in out.itertuples()]}


@app.post("/actuals", dependencies=[Depends(check_key)])
def add_actuals(days: list[ActualDay]):
    """Feed back the real sales once they are known (keeps lags fresh and powers monitoring)."""
    results = []
    for d in sorted(days, key=lambda x: x.date):
        try:
            results.append(store.upsert_actual(d.date, d.total_sales, d.open_stores, d.open_promo_stores))
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
    return {"stored": len(results), "history_ends": results[-1]["history_ends"] if results else None}
