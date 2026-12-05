"""Feature engineering shared by training, API, dashboard and monitoring.

It reproduces *exactly* the Milestone 2 / 3 features, so the model sees the same
inputs in production as it did in training:
  * calendar + cyclical features from the date
  * planned inputs: Open_Stores, Open_Promo_Stores, Promo_Coverage
  * history: Lag_1/7/14/30 and rolling stats built from *previous* days only
    (shift(1) -> no leakage)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import FEATURES, MIN_HISTORY_DAYS, TARGET


def calendar_features(dates: pd.Series) -> pd.DataFrame:
    d = pd.to_datetime(dates)
    out = pd.DataFrame(index=d.index)
    out["Year"] = d.dt.year
    out["Month"] = d.dt.month
    out["Quarter"] = d.dt.quarter
    out["DayOfWeek"] = d.dt.dayofweek            # Monday = 0 (as in Milestone 2)
    out["DayOfYear"] = d.dt.dayofyear
    out["IsWeekend"] = (out["DayOfWeek"] >= 5).astype(int)
    out["Month_Sin"] = np.sin(2 * np.pi * out["Month"] / 12)
    out["Month_Cos"] = np.cos(2 * np.pi * out["Month"] / 12)
    out["DayOfWeek_Sin"] = np.sin(2 * np.pi * out["DayOfWeek"] / 7)
    out["DayOfWeek_Cos"] = np.cos(2 * np.pi * out["DayOfWeek"] / 7)
    return out


def add_history_features(df: pd.DataFrame) -> pd.DataFrame:
    """Lag / rolling features for a *contiguous, sorted* daily frame (training use)."""
    df = df.sort_values("Date").reset_index(drop=True).copy()
    for lag in (1, 7, 14, 30):
        df[f"Lag_{lag}"] = df[TARGET].shift(lag)
    prev = df[TARGET].shift(1)
    df["Rolling_Mean_7"] = prev.rolling(7, min_periods=7).mean()
    df["Rolling_Mean_30"] = prev.rolling(30, min_periods=30).mean()
    df["Rolling_Std_7"] = prev.rolling(7, min_periods=7).std()
    return df


def promo_coverage(open_stores, open_promo_stores):
    open_stores = np.asarray(open_stores, dtype=float)
    open_promo_stores = np.asarray(open_promo_stores, dtype=float)
    return np.where(open_stores > 0, open_promo_stores / np.where(open_stores > 0, open_stores, 1), np.nan)


def build_training_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw daily frame -> modelling table (features + target), same as Milestone 3."""
    df = raw.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").drop_duplicates("Date").reset_index(drop=True)
    if "Promo_Coverage" not in df.columns or df["Promo_Coverage"].isna().all():
        df["Promo_Coverage"] = promo_coverage(df["Open_Stores"], df["Open_Promo_Stores"])
    cal = calendar_features(df["Date"])
    for c in cal.columns:                       # recompute calendar so a stale file cannot disagree
        df[c] = cal[c]
    df = add_history_features(df)
    data = df.dropna(subset=FEATURES + [TARGET]).reset_index(drop=True)
    gaps = data["Date"].diff().dt.days.dropna()
    if not (gaps == 1).all():
        raise ValueError(f"Dates are not contiguous (max gap {gaps.max()} days) - fill the gaps first.")
    return data


def feature_row(history: pd.DataFrame, date, open_stores: float, open_promo_stores: float) -> pd.DataFrame:
    """One-row feature frame for `date`, using only sales strictly before `date`.

    `history` needs columns Date and Total_Sales, contiguous up to date-1.
    """
    date = pd.Timestamp(date).normalize()
    h = history[history["Date"] < date].sort_values("Date")
    if len(h) < MIN_HISTORY_DAYS:
        raise ValueError(f"Need at least {MIN_HISTORY_DAYS} days of history before {date.date()}; have {len(h)}.")
    expected_last = date - pd.Timedelta(days=1)
    if h["Date"].iloc[-1] != expected_last:
        raise ValueError(
            f"History ends on {h['Date'].iloc[-1].date()} but a day-ahead forecast for {date.date()} needs "
            f"sales up to {expected_last.date()}. Add the missing actuals (POST /actuals) or use /forecast "
            f"(recursive multi-day forecast).")
    s = h[TARGET].astype(float).to_numpy()
    cal = calendar_features(pd.Series([date])).iloc[0]
    row = {c: cal[c] for c in cal.index}
    row["Open_Stores"] = float(open_stores)
    row["Open_Promo_Stores"] = float(open_promo_stores)
    row["Promo_Coverage"] = float(open_promo_stores) / float(open_stores) if open_stores > 0 else 0.0
    row["Lag_1"], row["Lag_7"], row["Lag_14"], row["Lag_30"] = s[-1], s[-7], s[-14], s[-30]
    row["Rolling_Mean_7"] = s[-7:].mean()
    row["Rolling_Mean_30"] = s[-30:].mean()
    row["Rolling_Std_7"] = s[-7:].std(ddof=1)
    return pd.DataFrame([row])[FEATURES]
