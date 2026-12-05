import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src import config as C
from src.features import build_training_frame, feature_row
from src.metrics import regression_metrics


def test_feature_list_matches_milestone3():
    assert len(C.FEATURES) == 20 and C.FEATURES[0] == "Year" and C.FEATURES[-1] == "Rolling_Std_7"


def test_serving_features_equal_training_features(raw):
    """The row built at serving time must equal the row built for training (no train/serve skew)."""
    data = build_training_frame(raw)
    i = len(data) - 5
    d = data.loc[i]
    hist = raw[raw["Date"] < d["Date"]]
    row = feature_row(hist, d["Date"], d["Open_Stores"], d["Open_Promo_Stores"]).iloc[0]
    np.testing.assert_allclose(row[C.FEATURES].astype(float).values, d[C.FEATURES].astype(float).values, rtol=1e-9)


def test_no_leakage_future_sales_do_not_change_features(raw):
    d = raw["Date"].iloc[300]
    a = feature_row(raw[raw["Date"] < d], d, 1100, 5)
    changed = raw.copy()
    changed.loc[changed["Date"] >= d, "Total_Sales"] *= 10
    b = feature_row(changed[changed["Date"] < d], d, 1100, 5)
    pd.testing.assert_frame_equal(a, b)


def test_feature_row_rejects_gap(raw):
    with pytest.raises(ValueError):
        feature_row(raw.iloc[:200], raw["Date"].iloc[205], 1100, 5)


def test_metrics_perfect_forecast():
    m = regression_metrics([1, 2, 3], [1, 2, 3])
    assert m["RMSE"] == 0 and m["WAPE (%)"] == 0 and m["R2"] == 1


def test_drift_flags_real_changes_but_not_noise(raw):
    from src.monitoring import drift_stats
    from src.train import make_baseline_stats
    data = build_training_frame(raw)
    ref = make_baseline_stats(data, {"WAPE (%)": 3.0})["reference"]
    calm = raw.tail(90)
    levels = {v["level"] for v in drift_stats(calm, ref).values()}
    assert levels == {"OK"}
    shocked = calm.copy()
    shocked["Open_Stores"] = (shocked["Open_Stores"] * 0.7).where(shocked["Open_Stores"] > 500, shocked["Open_Stores"])
    shocked["Open_Promo_Stores"] = shocked["Open_Promo_Stores"].clip(upper=shocked["Open_Stores"])
    st = drift_stats(shocked, ref)
    assert st["Open_Stores (mean on trading days)"]["level"] == "CRITICAL"
    out_of_range = calm.assign(Open_Stores=calm["Open_Stores"] + 500)
    assert drift_stats(out_of_range, ref)["Open_Stores outside training range"]["level"] == "CRITICAL"


def test_read_m2_accepts_excel_saved_as_csv(tmp_path, raw):
    from src.io_utils import read_m2
    x = tmp_path / "m2.csv"
    raw.to_excel(x, index=False, engine="openpyxl")          # an .xlsx with a .csv name
    assert len(read_m2(x)) == len(raw)
    raw.to_csv(tmp_path / "real.csv", index=False)
    assert len(read_m2(tmp_path / "real.csv")) == len(raw)


@pytest.fixture()
def client(trained, raw, tmp_path, monkeypatch):
    from app import api
    from src import store
    hist = raw[["Date", "Total_Sales", "Open_Stores", "Open_Promo_Stores"]]
    hist.to_csv(tmp_path / "history.csv", index=False)
    monkeypatch.setattr(store, "HISTORY_FILE", tmp_path / "history.csv")
    monkeypatch.setattr(store, "PREDICTIONS_LOG", tmp_path / "preds.csv")
    monkeypatch.setattr(api, "API_KEY", "")
    api.svc.path = trained[0]
    api.svc.model = None
    with TestClient(api.app) as c:
        yield c, raw["Date"].max()


def test_api_predict_forecast_actuals_flow(client):
    c, last = client
    assert c.get("/health").json()["status"] == "ok"
    nxt = (last + pd.Timedelta(days=1)).date().isoformat()
    r = c.post("/predict", json={"date": nxt, "open_stores": 1100, "open_promo_stores": 5})
    assert r.status_code == 200 and r.json()["predicted_total_sales"] > 0
    far = (last + pd.Timedelta(days=5)).date().isoformat()
    assert c.post("/predict", json={"date": far, "open_stores": 1100, "open_promo_stores": 5}).status_code == 409
    f = c.post("/forecast", json={"horizon": 5}).json()["forecast"]
    assert len(f) == 5 and [x["horizon"] for x in f] == [1, 2, 3, 4, 5]
    ok = c.post("/actuals", json=[{"date": nxt, "total_sales": 7e6, "open_stores": 1100, "open_promo_stores": 5}])
    assert ok.status_code == 200
    gap = (last + pd.Timedelta(days=9)).date().isoformat()
    assert c.post("/actuals", json=[{"date": gap, "total_sales": 7e6, "open_stores": 1100, "open_promo_stores": 5}]).status_code == 409


def test_api_validation(client):
    c, last = client
    bad = {"date": (last + pd.Timedelta(days=1)).date().isoformat(), "open_stores": 10, "open_promo_stores": 50}
    assert c.post("/predict", json=bad).status_code == 422       # promo stores > open stores
    assert c.post("/forecast", json={"horizon": 99}).status_code == 422
