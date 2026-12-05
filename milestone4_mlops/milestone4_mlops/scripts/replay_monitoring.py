"""Validate the monitor on REAL history (a back-test of the monitoring itself).

The deployed model is cut back to what it knew on the end of the validation block (as in Milestone 3); the last
60 days (the test block) are then replayed day by day as if they were live, and the monitor is run every 7 days.
Baseline accuracy = the validation WAPE of that model, so nothing is judged against numbers it has already seen.

    python scripts/replay_monitoring.py            # writes reports/replay_monitoring.csv / .json / .png
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src import config as C
from src.io_utils import read_m2
from src.metrics import regression_metrics
from src.monitoring import drift_check, performance_check
from src.train import load_data, make_baseline_stats, make_estimator, split_indices

data = load_data()
raw = read_m2(C.M2_FILE)[["Date", "Total_Sales", "Open_Stores", "Open_Promo_Stores"]].assign(Date=lambda d: pd.to_datetime(d["Date"]))
a, b = split_indices(len(data))
X, y = data[C.FEATURES], data[C.TARGET]
est_val = make_estimator("xgb").fit(X.iloc[:a], y.iloc[:a])
base_metrics = regression_metrics(y.iloc[a:b], est_val.predict(X.iloc[a:b]))
deployed = make_estimator("xgb").fit(X.iloc[:b], y.iloc[:b])
cut = data["Date"].iloc[b - 1]
baseline = make_baseline_stats(data.iloc[:b], base_metrics)


class Deployed:                                   # minimal stand-in for ModelService
    meta = {"trained_through": str(cut.date())}
    def predict(self, Xr): return deployed.predict(Xr[C.FEATURES])
    def reload_if_changed(self): pass


empty = pd.DataFrame(columns=["target_date", "horizon", "prediction"])
rows = []
for day in pd.date_range(cut + pd.Timedelta(days=14), data["Date"].iloc[-1], freq="7D"):
    hist = raw[raw["Date"] <= day]
    perf = performance_check(Deployed(), hist, baseline, preds=empty)
    dr = drift_check(hist, baseline)
    m = perf.get("metrics", {})
    rows.append({"checked_on": day.date(), "matched_days": perf["n_points"], "wape_pct": round(m.get("WAPE (%)", float("nan")), 2),
                 "bias_pct": round(m.get("Bias (%)", float("nan")), 2), "performance": perf["level"], "drift": dr["level"],
                 "warn_threshold": round(perf.get("warn_threshold_wape", float("nan")), 2)})
out = pd.DataFrame(rows)
C.REPORTS_DIR.mkdir(exist_ok=True)
out.to_csv(C.REPORTS_DIR / "replay_monitoring.csv", index=False)
# drift scan: every 90-day window of the full history vs a reference built from the whole history
from src.monitoring import drift_stats
full_ref = make_baseline_stats(data, base_metrics)["reference"]
scan = []
for i in range(0, len(raw) - C.DRIFT_WINDOW_DAYS + 1, 15):
    w = raw.iloc[i:i + C.DRIFT_WINDOW_DAYS]
    flags = {k: v["change"] for k, v in drift_stats(w, full_ref).items() if v["level"] != "OK"}
    if flags:
        scan.append({"from": str(w["Date"].iloc[0].date()), "to": str(w["Date"].iloc[-1].date()), "flags": flags})
n_windows = len(range(0, len(raw) - C.DRIFT_WINDOW_DAYS + 1, 15))
summary = {"model_trained_through": str(cut.date()), "replay_start": str((cut + pd.Timedelta(days=1)).date()),
           "replay_end": str(data["Date"].iloc[-1].date()), "baseline_val_wape_pct": round(base_metrics["WAPE (%)"], 2),
           "checks": len(out), "performance_alerts": int((out["performance"] != "OK").sum()),
           "drift_alerts": int((out["drift"] != "OK").sum()),
           "drift_scan": {"windows": n_windows, "flagged": len(scan), "first_flag": scan[0] if scan else None, "last_flag": scan[-1] if scan else None}}
(C.REPORTS_DIR / "replay_monitoring.json").write_text(json.dumps(summary, indent=2))
fig, ax = plt.subplots(figsize=(9, 3.4))
ax.plot(pd.to_datetime(out["checked_on"]), out["wape_pct"], "o-", label="14-day WAPE")
ax.plot(pd.to_datetime(out["checked_on"]), out["warn_threshold"], "--", color="orange", label="warning threshold")
ax.axhline(base_metrics["WAPE (%)"], color="gray", ls=":", label="baseline (validation)")
ax.set_ylabel("WAPE (%)"); ax.legend(); ax.set_title("Replay of the monitor on real data (deployed model, unseen days)")
fig.tight_layout(); fig.savefig(C.REPORTS_DIR / "replay_monitoring.png", dpi=150)
print(out.to_string(index=False)); print(json.dumps(summary, indent=2))
