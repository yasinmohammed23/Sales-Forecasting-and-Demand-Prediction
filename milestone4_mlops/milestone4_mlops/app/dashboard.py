"""Streamlit dashboard: real-time sales forecasts, accuracy and monitoring status.

Run:  streamlit run app/dashboard.py
Set API_URL (e.g. http://localhost:8000) to fetch forecasts through the REST API instead of loading the model directly.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

from src import config as C
from src import store
from src.forecast import backtest_day_ahead, recursive_forecast
from src.metrics import regression_metrics
from src.model_io import ModelService

API_URL = os.getenv("API_URL", "").rstrip("/")
API_KEY = os.getenv("API_KEY", "")

st.set_page_config(page_title="Rossmann Sales Forecast", page_icon="📈", layout="wide")


@st.cache_resource
def get_service() -> ModelService:
    return ModelService().load()


def money(v: float) -> str:
    return f"{v / 1e6:,.2f}M"


def get_forecast(horizon: int) -> pd.DataFrame:
    if API_URL:
        r = requests.post(f"{API_URL}/forecast", json={"horizon": horizon},
                          headers={"X-API-Key": API_KEY} if API_KEY else {}, timeout=30)
        r.raise_for_status()
        f = pd.DataFrame(r.json()["forecast"])
        f["date"] = pd.to_datetime(f["date"])
        return f.rename(columns={"predicted_total_sales": "prediction"})
    return recursive_forecast(get_service(), store.read_history(), horizon)


st.title("📈 Rossmann Sales Forecasting")
st.caption("Total daily sales across all stores · day-ahead model, multi-day forecasts are recursive")

try:
    svc = get_service()
    history = store.read_history()
except Exception as exc:
    st.error(f"Model or history not available: {exc}\n\nRun `python -m src.train` first.")
    st.stop()

meta = svc.meta
tab_fc, tab_perf, tab_mon, tab_model = st.tabs(["Forecast", "Accuracy", "Monitoring", "Model"])

# ------------------------------------------------------------------ forecast
with tab_fc:
    c1, c2 = st.columns([1, 3])
    with c1:
        horizon = st.slider("Forecast horizon (days)", 1, 30, 14)
        show_days = st.slider("History shown (days)", 30, 365, 120)
        st.info(f"Last actual: **{history['Date'].max().date()}**\n\nTrained through: **{meta.get('trained_through')}**")
    try:
        fc = get_forecast(horizon)
    except Exception as exc:
        st.error(f"Forecast failed: {exc}")
        st.stop()
    hist = history.tail(show_days)
    fig = go.Figure()
    fig.add_scatter(x=hist["Date"], y=hist[C.TARGET], name="Actual", line=dict(color="#4C72B0"))
    fig.add_scatter(x=fc["date"], y=fc["prediction"], name="Forecast", line=dict(color="#DD8452", dash="dash"), mode="lines+markers")
    fig.update_layout(height=420, margin=dict(l=0, r=0, t=10, b=0), yaxis_title="Total sales", legend=dict(orientation="h"))
    with c2:
        st.plotly_chart(fig, width="stretch")
    k1, k2, k3 = st.columns(3)
    k1.metric("Next day", money(fc["prediction"].iloc[0]), fc["date"].iloc[0].strftime("%a %d %b"))
    k2.metric(f"Next {min(7, horizon)} days (total)", money(fc["prediction"].head(7).sum()))
    k3.metric(f"All {horizon} days (total)", money(fc["prediction"].sum()))
    st.caption("Planned inputs (open stores / promotions) default to the same weekday last week. "
               "Use the API `/forecast` with a `plan` to supply your real promotion calendar.")
    out = fc.assign(date=fc["date"].dt.date, prediction=fc["prediction"].round(0))
    st.dataframe(out, width="stretch", hide_index=True)
    st.download_button("Download forecast (CSV)", out.to_csv(index=False), "forecast.csv", "text/csv")

# ------------------------------------------------------------------ accuracy
with tab_perf:
    days = st.slider("Back-test window (days)", 14, 90, 30)
    st.caption("Day-ahead predictions for recent days. Days up to the training end were seen by the model "
               "(in-sample) - only days AFTER the training end are an honest test.")
    bt = backtest_day_ahead(svc, history, days)
    tt = pd.Timestamp(meta.get("trained_through", "1970-01-01"))
    bt["sample"] = bt["date"].apply(lambda d: "out-of-sample" if d > tt else "in-sample")
    m = regression_metrics(bt["actual"], bt["prediction"])
    a, b, c, d = st.columns(4)
    a.metric("WAPE", f"{m['WAPE (%)']:.2f}%")
    b.metric("MAPE", f"{m['MAPE (%)']:.2f}%")
    c.metric("RMSE", money(m["RMSE"]))
    d.metric("Bias", f"{m['Bias (%)']:+.2f}%", help="Positive = under-forecasting")
    fig = go.Figure()
    fig.add_scatter(x=bt["date"], y=bt["actual"], name="Actual", line=dict(color="#4C72B0"))
    fig.add_scatter(x=bt["date"], y=bt["prediction"], name="Predicted", line=dict(color="#DD8452", dash="dash"))
    fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h"))
    st.plotly_chart(fig, width="stretch")
    tm = meta.get("test_metrics", {})
    if tm:
        st.write(f"**Reference (hold-out test at training time):** WAPE {tm.get('WAPE (%)', float('nan')):.2f}% · "
                 f"RMSE {money(tm.get('RMSE', float('nan')))} · R² {tm.get('R2', float('nan')):.3f}")

# ------------------------------------------------------------------ monitoring
with tab_mon:
    if C.MONITORING_REPORT.exists():
        rep = json.loads(C.MONITORING_REPORT.read_text())
        icon = {"OK": "🟢", "WARNING": "🟠", "CRITICAL": "🔴"}[rep["status"]]
        st.subheader(f"{icon} Status: {rep['status']}")
        st.caption(f"Checked at {rep['checked_at']} · model {rep['model_version']} · retrain recommended: **{rep['retrain_recommended']}**")
        p, dr = rep["performance"], rep["drift"]
        st.write("**Performance:**", p["message"])
        if "metrics" in p:
            st.write(f"WAPE {p['metrics']['WAPE (%)']:.2f}% (baseline {p['baseline_wape_pct']:.2f}%, warn > {p['warn_threshold_wape']:.2f}%, "
                     f"critical > {p['crit_threshold_wape']:.2f}%) over {p['n_points']} days ({p['period']})")
        st.write("**Drift:**", dr["message"])
        if dr.get("features"):
            st.dataframe(pd.DataFrame(dr["features"]).T, width="stretch")
        if C.MONITORING_HISTORY.exists():
            mh = pd.read_csv(C.MONITORING_HISTORY)
            st.line_chart(mh.set_index("checked_at")[["wape_pct"]])
    else:
        st.info("No monitoring report yet. Run `python -m src.monitoring`.")
    if C.ALERT_LOG.exists():
        with st.expander("Alert log"):
            st.code("\n".join(C.ALERT_LOG.read_text().splitlines()[-20:]))
    rl = C.REPORTS_DIR / "retrain_log.csv"
    if rl.exists():
        with st.expander("Retraining log"):
            st.dataframe(pd.read_csv(rl), hide_index=True)

# ------------------------------------------------------------------ model
with tab_model:
    st.json({k: meta.get(k) for k in ["model_name", "model_version", "trained_through", "n_training_days", "task"]})
    st.write("**Features used**", ", ".join(svc.features))
    st.write("**Hyper-parameters**")
    st.json(meta.get("hyperparameters", {}))
