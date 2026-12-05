import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402


def synthetic_raw(n_days=400, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2014-01-01", periods=n_days, freq="D")
    dow = dates.dayofweek.values
    open_stores = np.where(dow == 6, 30, 1100)
    promo = np.where((dow < 5) & (dates.isocalendar().week.values % 2 == 0), open_stores, 0)
    eff = np.array([1.1, 1.0, 0.97, 0.97, 1.0, 0.92, 0.1])[dow]
    sales = (open_stores * 6000 * eff * (1 + 0.2 * promo / open_stores) * rng.normal(1, 0.02, n_days)).astype(int)
    return pd.DataFrame({"Date": dates, "Total_Sales": sales, "Open_Stores": open_stores, "Open_Promo_Stores": promo})


@pytest.fixture(scope="session")
def raw():
    return synthetic_raw()


@pytest.fixture(scope="session")
def trained(raw, tmp_path_factory):
    from src.features import build_training_frame
    from src.train import train
    out = train(build_training_frame(raw), "gbr", use_mlflow=False, save=False)
    p = tmp_path_factory.mktemp("model") / "final_sales_model.pkl"
    joblib.dump({"model": out["model"], **out["meta"]}, p)
    return p, out
