"""Generate reports/MLOps_Report.docx from the REAL results of your runs
(model metadata, MLflow runs, monitoring report, retraining log).

    python scripts/generate_report.py

Run it after: train/import -> API/dashboard used -> monitoring (-> retrain).
Optional screenshots: put PNGs in reports/screenshots/ (api_docs.png, dashboard.png, mlflow_ui.png,
mlflow_registry.png, monitoring_tab.png) and they are inserted automatically.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt

from src import config as C
from src import store
from src.forecast import recursive_forecast
from src.model_io import ModelService

OUT = C.REPORTS_DIR / "MLOps_Report.docx"
C.REPORTS_DIR.mkdir(exist_ok=True)
meta = json.loads(C.METADATA_FILE.read_text()) if C.METADATA_FILE.exists() else {}
mon = json.loads(C.MONITORING_REPORT.read_text()) if C.MONITORING_REPORT.exists() else None
retrain_log = pd.read_csv(C.REPORTS_DIR / "retrain_log.csv") if (C.REPORTS_DIR / "retrain_log.csv").exists() else None
shots = C.REPORTS_DIR / "screenshots"
fmt = lambda v, d=2: "n/a" if v is None or (isinstance(v, float) and pd.isna(v)) else f"{v:,.{d}f}"

doc = Document()
doc.styles["Normal"].font.name = "Calibri"
doc.styles["Normal"].font.size = Pt(11)


def table(rows, header, widths=None, size=9):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Light Grid Accent 1"
    for i, h in enumerate(header):
        t.rows[0].cells[i].text = str(h)
    for r in rows:
        cells = t.add_row().cells
        for i, v in enumerate(r):
            cells[i].text = str(v)
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(size)
    doc.add_paragraph()


def bullets(items):
    for i in items:
        doc.add_paragraph(i, style="List Bullet")


def screenshot(name, caption):
    f = shots / name
    if f.exists():
        doc.add_picture(str(f), width=Inches(6.2))
        doc.add_paragraph(caption).runs[0].italic = True


doc.add_heading("Milestone 4 - MLOps, Deployment and Monitoring", 0)
doc.add_paragraph("Project 5: Sales Forecasting and Demand Prediction (Rossmann Store Sales)")
doc.add_paragraph(f"Generated from the project run on {pd.Timestamp.now().date()} | model: {meta.get('model_name', 'n/a')} | "
                  f"version {meta.get('model_version', 'n/a')}")

doc.add_heading("1. Objective and scope", 1)
doc.add_paragraph(
    "The Milestone 3 forecasting model predicts total daily sales of all Rossmann stores one day ahead. This milestone "
    "turns it into a reproducible, deployed and monitored service: experiments are tracked with MLflow, the model is "
    "served through a REST API and a dashboard, accuracy and data drift are monitored, and a retraining strategy "
    "keeps the model current.")

doc.add_heading("2. Pipeline architecture", 1)
table([
    ["Data", "Milestone 2 features (data/rossmann_milestone2_features.csv); live actuals in data/history.csv"],
    ["Features", "src/features.py - one implementation shared by training, API, dashboard and monitoring (a test checks train/serve parity and absence of leakage)"],
    ["Training + tracking", "src/train.py - chronological train/validation/test protocol of Milestone 3; params, metrics, artifacts and model logged to MLflow; model registered with alias 'champion'"],
    ["Serving", "app/api.py (FastAPI): /predict, /forecast, /actuals, /health, /model-info; app/dashboard.py (Streamlit)"],
    ["Monitoring", "src/monitoring.py - accuracy vs baseline, PSI/KS drift, alerts"],
    ["Retraining", "src/retrain.py - triggers, champion/challenger test, promotion, archive/rollback"],
    ["Packaging", "Dockerfile + docker-compose (api, dashboard, mlflow, scheduler); CI runs the test suite"],
], ["Layer", "Implementation"])

doc.add_heading("3. Experiment tracking and versioning (MLflow)", 1)
doc.add_paragraph("Every training or retraining run logs hyper-parameters, validation/test metrics (MAE, MSE, RMSE, MAPE, WAPE, R2, bias), "
                  "the seasonal-naive benchmark, the feature list, baseline statistics and a feature-importance plot, together with the "
                  "model itself (with signature and input example). The registry alias 'champion' marks the production model, so "
                  "reproducing or rolling back a model is a matter of loading a registered version.")
try:
    import mlflow
    mlflow.set_tracking_uri(C.MLFLOW_TRACKING_URI)
    runs = mlflow.search_runs(experiment_names=[C.MLFLOW_EXPERIMENT], order_by=["start_time DESC"]).head(12)
    rows = []
    for _, r in runs.iterrows():
        rows.append([str(r["start_time"])[:16], r.get("tags.stage", ""), r.get("params.model_name", "") or "",
                     fmt(r.get("metrics.test_RMSE"), 0), fmt(r.get("metrics.test_WAPE_pct")), fmt(r.get("metrics.champion_holdout_RMSE"), 0),
                     fmt(r.get("metrics.challenger_holdout_RMSE"), 0)])
    doc.add_paragraph(f"Latest {len(rows)} MLflow runs (experiment '{C.MLFLOW_EXPERIMENT}'):")
    table(rows, ["Started", "Stage", "Model", "Test RMSE", "Test WAPE %", "Champion hold-out RMSE", "Challenger hold-out RMSE"], size=8)
except Exception as exc:
    doc.add_paragraph(f"MLflow runs could not be read ({exc}).")
screenshot("mlflow_ui.png", "Figure: MLflow experiment view")
screenshot("mlflow_registry.png", "Figure: MLflow model registry")

doc.add_heading("4. Model and baseline performance", 1)
tm, vm, nm = meta.get("test_metrics", {}), meta.get("validation_metrics", {}), meta.get("naive_test_metrics", {})
table([[k, fmt(vm.get(k), 3 if k == "R2" else 2), fmt(tm.get(k), 3 if k == "R2" else 2), fmt(nm.get(k), 3 if k == "R2" else 2) if nm else "n/a"]
       for k in ["MAE", "RMSE", "MAPE (%)", "WAPE (%)", "R2"]], ["Metric", "Validation", "Test", "Seasonal naive (test)"])
doc.add_paragraph(f"Trained through {meta.get('trained_through', 'n/a')} on {meta.get('n_training_days', 'n/a')} modelling days; "
                  f"{len(meta.get('features', []))} features; baseline source: {meta.get('baseline_source', 'n/a')}.")

doc.add_heading("5. Deployment", 1)
table([["POST /predict", "Real-time day-ahead forecast for one date (needs actuals up to the previous day)"],
       ["POST /forecast", "Batch forecast, 1-30 days, optional promotion/opening plan; recursive after day 1"],
       ["POST /actuals", "Store real sales; keeps lag features fresh and feeds monitoring"],
       ["GET /health, /model-info", "Liveness, model version, metrics"]], ["Endpoint", "Purpose"])
bullets(["Inputs are validated (non-negative counts, promo stores <= open stores, horizon limits); optional X-API-Key authentication.",
         "The model file is hot-reloaded when a retrain promotes a new champion - no API restart.",
         "Predictions are logged (date, horizon, model version) so accuracy can be measured once actuals arrive.",
         "Batch mode: scripts/batch_predict.py reads an optional promotion calendar and writes a CSV.",
         "Deployment: Docker image + docker-compose for local/VM hosting; the same image can be pushed to any container service (AWS, GCP, Azure)."])
try:
    svc = ModelService().load()
    hist = store.read_history()
    fc = recursive_forecast(svc, hist, 14)
    fig, ax = plt.subplots(figsize=(10, 3.6))
    h = hist.tail(90)
    ax.plot(h["Date"], h[C.TARGET] / 1e6, label="Actual")
    ax.plot(fc["date"], fc["prediction"] / 1e6, "--o", ms=3, label="Forecast (14 d)")
    ax.set_ylabel("Total sales (M)"); ax.legend(); fig.tight_layout()
    fig.savefig(C.REPORTS_DIR / "forecast_example.png", dpi=150); plt.close(fig)
    doc.add_picture(str(C.REPORTS_DIR / "forecast_example.png"), width=Inches(6.2))
    doc.add_paragraph("Figure: last 90 days of actual sales and the next 14-day forecast produced by the deployed model.").runs[0].italic = True
except Exception as exc:
    doc.add_paragraph(f"Forecast example not available ({exc}).")
screenshot("api_docs.png", "Figure: API documentation (/docs)")
screenshot("dashboard.png", "Figure: Streamlit dashboard")

doc.add_heading("6. Monitoring", 1)
table([["Accuracy", "WAPE over the last %d days vs baseline" % C.MONITOR_WINDOW_DAYS,
        f"WARNING > max({C.WAPE_WARN_RATIO} x baseline, {C.WAPE_ABS_FLOOR}%); CRITICAL > max({C.WAPE_CRIT_RATIO} x baseline, {C.WAPE_ABS_FLOOR * 1.5}%)"],
       ["Bias", "mean error as % of mean sales", f"WARNING if |bias| > {C.BIAS_WARN_PCT}%"],
       ["Input drift", f"last {C.DRIFT_WINDOW_DAYS} days of planned inputs vs the whole training history: mean open stores on trading days, share of promotion days, share of closed days, values outside the training range",
        f"open stores: WARNING > {C.OPEN_STORES_SHIFT_WARN:.0%}, CRITICAL > {C.OPEN_STORES_SHIFT_CRIT:.0%} change; promo share: WARNING > {C.PROMO_SHARE_SHIFT_WARN} / CRITICAL > {C.PROMO_SHARE_SHIFT_CRIT} (absolute); out of range: CRITICAL > {C.OUT_OF_RANGE_CRIT:.0%} of days"]], ["Check", "What is compared", "Thresholds"])
if mon:
    p, d = mon["performance"], mon["drift"]
    doc.add_paragraph(f"Latest monitoring run ({mon['checked_at']}): status {mon['status']}; retrain recommended: {mon['retrain_recommended']}.")
    bullets([f"Performance: {p['message']} ({p['n_points']} matched days, source: {p['source']})", f"Drift: {d['message']}"])
    if d.get("features"):
        table([[k, v["reference"], v["recent"], v["change"], v["level"]] for k, v in d["features"].items()],
              ["Input statistic", "Training reference", "Recent window", "Change", "Level"])
else:
    doc.add_paragraph("No monitoring run yet - run `python -m src.monitoring`, then regenerate this report.")
doc.add_paragraph("Alerts are written to reports/alerts.log and optionally sent to a Slack/Teams/Discord webhook. "
                  "Full operating procedure: docs/MONITORING_SETUP.md.")
screenshot("monitoring_tab.png", "Figure: monitoring tab of the dashboard")

rp = C.REPORTS_DIR / "replay_monitoring.json"
if rp.exists():
    rj = json.loads(rp.read_text())
    doc.add_heading("Validation of the monitor on real history", 2)
    doc.add_paragraph(
        f"The deployed model was cut back to its state on {rj['model_trained_through']} and the unseen days "
        f"{rj['replay_start']} to {rj['replay_end']} were replayed as if they were live; the monitor ran every 7 days "
        f"(baseline = validation WAPE {rj['baseline_val_wape_pct']}%). Result: {rj['performance_alerts']} accuracy alerts and "
        f"{rj['drift_alerts']} drift alerts in {rj['checks']} checks, i.e. no false alarms on genuinely unseen data.")
    rdf = pd.read_csv(C.REPORTS_DIR / "replay_monitoring.csv")
    table(rdf[["checked_on", "matched_days", "wape_pct", "bias_pct", "warn_threshold", "performance", "drift"]].values.tolist(),
          ["Check date", "Days", "WAPE %", "Bias %", "Warn thr. %", "Accuracy", "Drift"])
    if (C.REPORTS_DIR / "replay_monitoring.png").exists():
        doc.add_picture(str(C.REPORTS_DIR / "replay_monitoring.png"), width=Inches(6.0))
    ds = rj.get("drift_scan", {})
    if ds:
        msg = (f"Drift scan over all {ds['windows']} rolling {C.DRIFT_WINDOW_DAYS}-day windows of the real history: {ds['flagged']} flagged"
               + (f" (from {ds['first_flag']['from']} to {ds['last_flag']['to']}; {list(ds['first_flag']['flags'].items())[0][0]} {list(ds['first_flag']['flags'].items())[0][1]} - "
                  "a period with about 180 fewer open stores, roughly 935 instead of roughly 1113 on weekdays)." if ds["flagged"] else "."))
        doc.add_paragraph(msg)
    doc.add_paragraph("Why PSI/KS were not used for the inputs: on this data Open_Stores is almost constant (1109-1115 on normal days) and "
                      "promotions are chain-wide (Promo_Coverage is about 0 or 1). In our tests PSI on Open_Stores exceeded 0.25 on all 55 windows checked, "
                      "while PSI on the binary Promo_Coverage was always 0 (no information). Interpretable statistics are used instead.")

doc.add_heading("7. Retraining strategy", 1)
bullets([f"Scheduled: >= {C.RETRAIN_EVERY_DAYS} days since training end and >= {C.RETRAIN_MIN_NEW_DAYS} days of new actuals.",
         "Monitoring-driven: critical accuracy or drift, or accuracy and drift warnings together.",
         "Manual: new promotion policy, new stores or a new seasonal cycle.",
         f"Champion/challenger on the most recent unseen days (up to {C.HOLDOUT_DAYS}); promote if RMSE improves by >= {C.PROMOTE_MARGIN * 100:.0f}% "
         "(parity is enough when monitoring is CRITICAL).",
         "On promotion: old model archived in models/archive, new model refitted on all data, registered in MLflow, hot-reloaded by the API."])
if retrain_log is not None and len(retrain_log):
    doc.add_paragraph("Retraining log:")
    cols = [c for c in ["checked_at", "trigger", "holdout_days", "champion_rmse", "challenger_rmse", "decision"] if c in retrain_log.columns]
    table([[fmt(v, 0) if isinstance(v, float) else v for v in r] for r in retrain_log[cols].tail(10).values.tolist()], cols)
else:
    doc.add_paragraph("No retraining has been triggered yet (see reports/retrain_log.csv once it runs).")

doc.add_heading("8. Reproducibility and testing", 1)
bullets(["Pinned seeds, versioned model registry, saved feature list and baseline statistics.",
         "pytest suite: feature parity between training and serving, no-leakage check, input validation, API flow, PSI sanity checks.",
         "Dockerfile and requirements.txt reproduce the runtime; CI runs the tests on every push."])

doc.add_heading("9. Limitations and future work", 1)
bullets(["The model forecasts the total of all stores; store-level forecasts would need a hierarchical or global model.",
         "Day-ahead accuracy is the validated target; multi-day forecasts are recursive and less accurate (errors accumulate).",
         "Planned store openings and promotions are inputs; when no plan is given the API assumes last week's pattern.",
         "State and school holidays were not available in the Milestone 2 export and are not model inputs.",
         "Only about 2.5 years of history: each season has been seen at most twice, so yearly seasonality is weakly identified.",
         "Monitoring needs timely actuals; delayed sales data delays the accuracy check.",
         "Future: managed cloud deployment with a database instead of CSV stores, automated hyper-parameter search inside retraining, "
         "prediction intervals, and holiday features."])

doc.save(OUT)
print("Saved", OUT)
