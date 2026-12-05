"""Create a SYNTHETIC Rossmann-like daily dataset so the whole pipeline can run
before you plug in your real Milestone 2 file.

>>> Demo only. Replace data/rossmann_milestone2_features.csv with your real file. <<<
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import M2_FILE  # noqa: E402

rng = np.random.default_rng(42)
dates = pd.date_range("2013-01-01", "2015-07-31", freq="D")
dow = dates.dayofweek.values
open_stores = np.where(dow == 6, rng.integers(25, 40, len(dates)), rng.integers(1090, 1115, len(dates)))
promo_flag = ((dow < 5) & (dates.isocalendar().week.values % 2 == 0)).astype(int)
open_promo = np.where((open_stores > 100) & (promo_flag == 1), open_stores, 0)       # promotions are chain-wide, as in Rossmann
dow_eff = np.array([1.10, 1.02, 0.97, 0.97, 1.0, 0.92, 0.10])[dow]
trend = 1 + 0.0002 * np.arange(len(dates))
xmas = 1 + 0.15 * (dates.month.values == 12)
per_store = 6100 * dow_eff * trend * xmas * (1 + 0.25 * open_promo / np.maximum(open_stores, 1))
sales = (open_stores * per_store * rng.normal(1, 0.025, len(dates))).astype(int)
df = pd.DataFrame({"Date": dates, "Total_Sales": sales, "Total_Customers": (sales / 9.4).astype(int),
                   "Open_Stores": open_stores, "Open_Promo_Stores": open_promo})
M2_FILE.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(M2_FILE, index=False)
print(f"Wrote DEMO data: {M2_FILE}  ({len(df)} days)")
