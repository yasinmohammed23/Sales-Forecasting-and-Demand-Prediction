"""Forecasting logic used by the API, the dashboard and the batch script."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import TARGET
from .features import feature_row
from .model_io import ModelService


def default_plan_for(history: pd.DataFrame, date: pd.Timestamp) -> tuple[float, float]:
    """Planned inputs when the caller gives none: same weekday last week (store-opening
    pattern - e.g. most stores closed on Sundays - and promo calendar usually repeat weekly)."""
    ref = history[history["Date"] == date - pd.Timedelta(days=7)]
    if ref.empty:
        ref = history.tail(7)[history.tail(7)["Date"].dt.dayofweek == date.dayofweek]
    r = ref.iloc[-1]
    return float(r["Open_Stores"]), float(r["Open_Promo_Stores"])


def predict_day_ahead(svc: ModelService, history: pd.DataFrame, date, open_stores: float, open_promo_stores: float) -> float:
    X = feature_row(history, date, open_stores, open_promo_stores)
    return max(0.0, float(svc.predict(X)[0]))


def recursive_forecast(svc: ModelService, history: pd.DataFrame, horizon: int,
                       plan: dict | None = None) -> pd.DataFrame:
    """Forecast `horizon` days after the last actual. Day 1 is a true day-ahead forecast;
    later days feed earlier predictions back as lags (errors accumulate -> accuracy drops with horizon).

    plan: {Timestamp: (open_stores, open_promo_stores)} overrides the default planned inputs.
    """
    plan = {pd.Timestamp(k).normalize(): v for k, v in (plan or {}).items()}
    h = history[["Date", TARGET, "Open_Stores", "Open_Promo_Stores"]].copy()
    start = h["Date"].max() + pd.Timedelta(days=1)
    rows = []
    for i in range(horizon):
        d = start + pd.Timedelta(days=i)
        os_, ops = plan.get(d) or default_plan_for(h, d)
        y_hat = predict_day_ahead(svc, h, d, os_, ops)
        rows.append({"date": d, "horizon": i + 1, "prediction": y_hat,
                     "open_stores": os_, "open_promo_stores": ops})
        h = pd.concat([h, pd.DataFrame([{"Date": d, TARGET: y_hat, "Open_Stores": os_, "Open_Promo_Stores": ops}])],
                      ignore_index=True)
    return pd.DataFrame(rows)


def backtest_day_ahead(svc: ModelService, history: pd.DataFrame, days: int = 30) -> pd.DataFrame:
    """Day-ahead predictions for the last `days` actual days (each uses only earlier actuals)."""
    out = []
    for d in history["Date"].tail(days):
        r = history[history["Date"] == d].iloc[0]
        p = predict_day_ahead(svc, history, d, r["Open_Stores"], r["Open_Promo_Stores"])
        out.append({"date": d, "actual": float(r[TARGET]), "prediction": p})
    return pd.DataFrame(out)
