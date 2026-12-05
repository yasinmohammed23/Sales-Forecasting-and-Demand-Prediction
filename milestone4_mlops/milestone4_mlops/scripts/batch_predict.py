"""Batch forecasting from the command line (file in -> file out).

    python scripts/batch_predict.py --horizon 14 --out forecast.csv
    python scripts/batch_predict.py --plan promo_calendar.csv --horizon 14 --out forecast.csv

promo_calendar.csv (optional) columns: date, open_stores, open_promo_stores
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd

from src import store
from src.forecast import recursive_forecast
from src.model_io import ModelService

ap = argparse.ArgumentParser()
ap.add_argument("--horizon", type=int, default=7)
ap.add_argument("--plan")
ap.add_argument("--out", default="forecast.csv")
ap.add_argument("--log", action="store_true", help="also append the forecasts to the prediction log (for monitoring)")
a = ap.parse_args()

svc = ModelService().load()
hist = store.read_history()
plan = {}
if a.plan:
    p = pd.read_csv(a.plan, parse_dates=["date"])
    plan = {r.date: (r.open_stores, r.open_promo_stores) for r in p.itertuples()}
out = recursive_forecast(svc, hist, a.horizon, plan)
out.to_csv(a.out, index=False)
if a.log:
    store.log_predictions([{"target_date": r.date.date(), "horizon": r.horizon, "prediction": r.prediction,
                            "model_version": svc.version, "open_stores": r.open_stores,
                            "open_promo_stores": r.open_promo_stores} for r in out.itertuples()])
print(out.assign(prediction=out["prediction"].round(0)).to_string(index=False))
print("Saved", a.out)
