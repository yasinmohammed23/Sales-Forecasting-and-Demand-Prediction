"""Model monitoring: performance tracking, data/demand drift detection and alerts.

    python -m src.monitoring            # prints + saves reports/monitoring_report.json
    exit code: 0 = OK, 1 = WARNING, 2 = CRITICAL   (so cron / CI can react)

Checks
  1. PERFORMANCE  recent day-ahead forecasts vs actual sales (WAPE, RMSE, bias) compared with the
                  baseline measured on the hold-out test block at training time.
  2. DRIFT        recent planned inputs (open stores, promotion days, closed days, out-of-range values) vs the
                  training history. Sales-level shifts are caught by the bias check in 1.
  3. ALERTS       written to reports/alerts.log and (optionally) POSTed to a webhook.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

from . import config as C
from . import store
from .features import build_training_frame
from .forecast import predict_day_ahead
from .metrics import regression_metrics
from .model_io import ModelService

LEVELS = {"OK": 0, "WARNING": 1, "CRITICAL": 2}


# --------------------------------------------------------------------------- performance
def _shadow_predictions(svc: ModelService, history: pd.DataFrame, after: pd.Timestamp) -> pd.DataFrame:
    """Day-ahead predictions the champion WOULD have made for days after its training end
    (honest out-of-sample: the model never saw these days)."""
    rows = []
    for d in history.loc[history["Date"] > after, "Date"]:
        r = history[history["Date"] == d].iloc[0]
        try:
            p = predict_day_ahead(svc, history, d, r["Open_Stores"], r["Open_Promo_Stores"])
        except ValueError:
            continue
        rows.append({"target_date": d, "prediction": p})
    return pd.DataFrame(rows, columns=["target_date", "prediction"])


def performance_check(svc, history: pd.DataFrame, baseline: dict, preds: pd.DataFrame | None = None) -> dict:
    trained_through = pd.Timestamp(svc.meta.get("trained_through", history["Date"].min()))
    preds = store.read_predictions() if preds is None else preds
    preds = preds[(preds["horizon"] == 1) & (preds["target_date"] > trained_through)]
    logged = preds[["target_date", "prediction"]]
    shadow = _shadow_predictions(svc, history, trained_through)
    source = "prediction_log"
    if len(logged) < C.MIN_EVAL_POINTS and len(shadow):
        merged = pd.concat([logged, shadow[~shadow["target_date"].isin(logged["target_date"])]])
        source = "prediction_log + shadow_day_ahead" if len(logged) else "shadow_day_ahead"
    else:
        merged = logged
    merged = merged.assign(target_date=pd.to_datetime(merged["target_date"]))
    merged = merged.merge(history[["Date", C.TARGET]], left_on="target_date", right_on="Date")
    merged = merged.sort_values("target_date").tail(C.MONITOR_WINDOW_DAYS)

    base_wape = float(baseline.get("baseline_metrics", {}).get("WAPE (%)", np.nan))
    out = {"source": source, "n_points": int(len(merged)), "baseline_wape_pct": base_wape,
           "window_days": C.MONITOR_WINDOW_DAYS}
    if len(merged) < C.MIN_EVAL_POINTS:
        out.update(status="INSUFFICIENT_DATA", level="OK",
                   message=f"Only {len(merged)} matched days after {trained_through.date()}; need {C.MIN_EVAL_POINTS}.")
        return out
    m = regression_metrics(merged[C.TARGET], merged["prediction"])
    warn_thr = max(base_wape * C.WAPE_WARN_RATIO, C.WAPE_ABS_FLOOR) if not np.isnan(base_wape) else C.WAPE_ABS_FLOOR
    crit_thr = max(base_wape * C.WAPE_CRIT_RATIO, C.WAPE_ABS_FLOOR * 1.5) if not np.isnan(base_wape) else C.WAPE_ABS_FLOOR * 1.5
    level, reasons = "OK", []
    if m["WAPE (%)"] > crit_thr:
        level = "CRITICAL"; reasons.append(f"WAPE {m['WAPE (%)']:.2f}% > critical threshold {crit_thr:.2f}%")
    elif m["WAPE (%)"] > warn_thr:
        level = "WARNING"; reasons.append(f"WAPE {m['WAPE (%)']:.2f}% > warning threshold {warn_thr:.2f}%")
    if abs(m["Bias (%)"]) > C.BIAS_WARN_PCT:
        level = max(level, "WARNING", key=LEVELS.get)
        reasons.append(f"systematic bias {m['Bias (%)']:+.1f}% ({'under' if m['Bias (%)'] > 0 else 'over'}-forecasting)")
    out.update(metrics=m, warn_threshold_wape=warn_thr, crit_threshold_wape=crit_thr, level=level,
               status=level, message="; ".join(reasons) or "Forecast accuracy within expected range.",
               period=f"{merged['target_date'].min().date()} -> {merged['target_date'].max().date()}")
    return out


# --------------------------------------------------------------------------------- drift
def _level(value: float, warn: float, crit: float) -> str:
    return "CRITICAL" if value > crit else "WARNING" if value > warn else "OK"


def drift_stats(window: pd.DataFrame, ref: dict) -> dict:
    """Compare the recent window of planned inputs with the training reference."""
    thr = ref["trading_threshold"]
    trading = window[window["Open_Stores"] >= thr]
    cov = np.where(window["Open_Stores"] > 0, window["Open_Promo_Stores"] / window["Open_Stores"].clip(lower=1), 0)
    out = {}
    if len(trading):
        rel = float(trading["Open_Stores"].mean() / ref["open_stores_mean"] - 1)
        out["Open_Stores (mean on trading days)"] = {
            "reference": round(ref["open_stores_mean"], 1), "recent": round(float(trading["Open_Stores"].mean()), 1),
            "change": f"{rel:+.1%}", "level": _level(abs(rel), C.OPEN_STORES_SHIFT_WARN, C.OPEN_STORES_SHIFT_CRIT)}
        share = float((pd.Series(cov, index=window.index)[trading.index] > 0.5).mean())
        d = share - ref["promo_share"]
        out["Promotion days (share of trading days)"] = {
            "reference": round(ref["promo_share"], 3), "recent": round(share, 3), "change": f"{d:+.3f}",
            "level": _level(abs(d), C.PROMO_SHARE_SHIFT_WARN, C.PROMO_SHARE_SHIFT_CRIT)}
    closed = float((window["Open_Stores"] < thr).mean())
    d = closed - ref["closed_share"]
    out["Closed-day share"] = {"reference": round(ref["closed_share"], 3), "recent": round(closed, 3), "change": f"{d:+.3f}",
                               "level": "WARNING" if abs(d) > C.CLOSED_SHARE_SHIFT_WARN else "OK"}
    for col, (lo, hi) in ref["ranges"].items():
        oor = float(((window[col] < lo) | (window[col] > hi)).mean())
        out[f"{col} outside training range"] = {"reference": f"[{lo:.0f}, {hi:.0f}]", "recent": f"{oor:.1%} of days", "change": "",
                                                 "level": "CRITICAL" if oor > C.OUT_OF_RANGE_CRIT else "WARNING" if oor > 0 else "OK"}
    return out


def drift_check(history: pd.DataFrame, baseline: dict) -> dict:
    window = history.tail(C.DRIFT_WINDOW_DAYS)
    if len(window) < C.MIN_DRIFT_POINTS:
        return {"level": "OK", "status": "INSUFFICIENT_DATA", "features": {},
                "message": f"Only {len(window)} recent days; need {C.MIN_DRIFT_POINTS}."}
    feats = drift_stats(window, baseline["reference"])
    level = "OK"
    for v in feats.values():
        level = max(level, v["level"], key=LEVELS.get)
    flagged = [f"{k} ({v['change'] or v['recent']})" for k, v in feats.items() if v["level"] != "OK"]
    return {"level": level, "status": level, "features": feats, "window_days": int(len(window)),
            "message": ("Shift detected in: " + ", ".join(flagged)) if flagged else "No significant drift in the planned inputs."}


# --------------------------------------------------------------------------------- alerts
def send_alert(level: str, message: str, report: dict) -> None:
    C.REPORTS_DIR.mkdir(exist_ok=True)
    line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} [{level}] {message}"
    with open(C.ALERT_LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    print("ALERT:", line)
    if C.ALERT_WEBHOOK_URL:
        try:
            requests.post(C.ALERT_WEBHOOK_URL, json={"text": f"Sales forecast monitor [{level}]: {message}"}, timeout=10)
        except requests.RequestException as exc:
            print("Webhook failed:", exc)


def run_monitoring(send_alerts: bool = True) -> dict:
    svc = ModelService().load()
    baseline = json.loads(C.BASELINE_FILE.read_text())
    history = store.read_history()
    perf = performance_check(svc, history, baseline)
    drift = drift_check(history, baseline)
    level = max(perf["level"], drift["level"], key=LEVELS.get)
    retrain = (perf["level"] == "CRITICAL" or drift["level"] == "CRITICAL"
               or (perf["level"] == "WARNING" and drift["level"] == "WARNING"))
    report = {"checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "model_version": svc.version, "trained_through": svc.meta.get("trained_through"),
              "history_ends": str(history["Date"].max().date()), "status": level,
              "retrain_recommended": bool(retrain), "performance": perf, "drift": drift}
    C.REPORTS_DIR.mkdir(exist_ok=True)
    C.MONITORING_REPORT.write_text(json.dumps(report, indent=2, default=str))
    row = pd.DataFrame([{"checked_at": report["checked_at"], "model_version": svc.version, "status": level,
                         "wape_pct": perf.get("metrics", {}).get("WAPE (%)"), "bias_pct": perf.get("metrics", {}).get("Bias (%)"),
                         "n_points": perf["n_points"], "n_drift_flags": sum(v["level"] != "OK" for v in drift["features"].values()),
                         "retrain_recommended": retrain}])
    row.to_csv(C.MONITORING_HISTORY, mode="a", header=not C.MONITORING_HISTORY.exists(), index=False)
    if send_alerts and level != "OK":
        send_alert(level, f"{perf['message']} | {drift['message']}" + (" -> RETRAIN RECOMMENDED" if retrain else ""), report)
    return report


if __name__ == "__main__":
    rep = run_monitoring()
    print(json.dumps({k: rep[k] for k in ("checked_at", "model_version", "status", "retrain_recommended")}, indent=2))
    print("Performance:", rep["performance"]["message"])
    print("Drift      :", rep["drift"]["message"])
    sys.exit(LEVELS[rep["status"]])
