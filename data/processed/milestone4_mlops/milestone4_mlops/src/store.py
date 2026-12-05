"""Tiny CSV-backed stores: sales history (actuals) and the prediction log.

CSV keeps the project dependency-free and easy to inspect. In a larger deployment
replace this module with a database (Postgres / BigQuery) - the rest of the code only
uses these functions.
"""
from __future__ import annotations

import threading
from datetime import datetime, timezone

import pandas as pd

from .config import HISTORY_FILE, PREDICTIONS_LOG

_lock = threading.Lock()
HISTORY_COLS = ["Date", "Total_Sales", "Open_Stores", "Open_Promo_Stores"]
PRED_COLS = ["logged_at", "target_date", "horizon", "prediction", "model_version",
             "open_stores", "open_promo_stores"]


def read_history() -> pd.DataFrame:
    if not HISTORY_FILE.exists():
        raise FileNotFoundError(f"{HISTORY_FILE} missing - run `python -m src.train` first (it seeds the history).")
    h = pd.read_csv(HISTORY_FILE, usecols=HISTORY_COLS, parse_dates=["Date"])
    return h.sort_values("Date").drop_duplicates("Date", keep="last").reset_index(drop=True)


def upsert_actual(date, total_sales: float, open_stores: float, open_promo_stores: float) -> dict:
    """Add (or correct) one day of actual sales. Rejects gaps so history stays contiguous."""
    date = pd.Timestamp(date).normalize()
    with _lock:
        h = read_history()
        last = h["Date"].max()
        if date > last + pd.Timedelta(days=1):
            raise ValueError(f"Gap: history ends on {last.date()}; next accepted date is {(last + pd.Timedelta(days=1)).date()}.")
        new = pd.DataFrame([[date, total_sales, open_stores, open_promo_stores]], columns=HISTORY_COLS)
        h = pd.concat([h[h["Date"] != date], new]).sort_values("Date")
        h.to_csv(HISTORY_FILE, index=False)
    return {"date": str(date.date()), "history_ends": str(h["Date"].max().date()), "history_days": int(len(h))}


def log_predictions(rows: list[dict]) -> None:
    if not rows:
        return
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    df = pd.DataFrame([{**r, "logged_at": now} for r in rows])[PRED_COLS]
    with _lock:
        df.to_csv(PREDICTIONS_LOG, mode="a", header=not PREDICTIONS_LOG.exists(), index=False)


def read_predictions() -> pd.DataFrame:
    if not PREDICTIONS_LOG.exists():
        return pd.DataFrame(columns=PRED_COLS)
    p = pd.read_csv(PREDICTIONS_LOG, parse_dates=["target_date"])
    # keep the most recent prediction for each (target_date, horizon)
    return p.sort_values("logged_at").drop_duplicates(["target_date", "horizon"], keep="last").reset_index(drop=True)
