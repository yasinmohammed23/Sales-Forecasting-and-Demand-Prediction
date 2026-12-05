"""Model retraining strategy: trigger -> challenger -> compare -> promote (or keep champion).

    python -m src.retrain               # run only if a trigger fires
    python -m src.retrain --force       # retrain now
    python -m src.retrain --dry-run     # evaluate, but never replace the deployed model

TRIGGERS (any one is enough)
  1. schedule     >= RETRAIN_EVERY_DAYS since the champion's training end AND >= RETRAIN_MIN_NEW_DAYS of new actuals
                  (the retail cycle is weekly/yearly, so monthly refreshes keep lags/seasonality current)
  2. monitoring   src.monitoring recommends a retrain (critical accuracy loss or accuracy+drift warnings)
  3. manual       --force  (e.g. new promotion policy, store openings, a new year of data)

PROMOTION RULE (champion/challenger, strictly out-of-sample)
  hold-out = the most recent days that the deployed champion has NOT seen (up to HOLDOUT_DAYS)
  challenger is fitted on everything BEFORE the hold-out; champion is the model currently deployed.
  Promote if challenger RMSE <= champion RMSE * (1 - PROMOTE_MARGIN); if monitoring is CRITICAL, parity is enough.
  On promotion: archive the old model, refit on ALL data, save, register in MLflow with alias "champion".
  The API reloads the new file automatically (no restart).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone

import joblib
import pandas as pd

from . import config as C
from . import store
from .features import build_training_frame
from .metrics import regression_metrics
from .monitoring import run_monitoring
from .train import MODEL_LABELS, make_estimator, train

KIND_BY_LABEL = {v: k for k, v in MODEL_LABELS.items()}


def decide_trigger(meta: dict, history: pd.DataFrame, force: bool, monitor_report: dict | None) -> tuple[str | None, int]:
    trained_through = pd.Timestamp(meta["trained_through"])
    new_days = int((history["Date"] > trained_through).sum())
    if force:
        return "manual", new_days
    if monitor_report and monitor_report["retrain_recommended"]:
        return "monitoring", new_days
    since = (history["Date"].max() - trained_through).days
    if since >= C.RETRAIN_EVERY_DAYS and new_days >= C.RETRAIN_MIN_NEW_DAYS:
        return "schedule", new_days
    return None, new_days


def log_retrain(row: dict) -> None:
    C.REPORTS_DIR.mkdir(exist_ok=True)
    f = C.REPORTS_DIR / "retrain_log.csv"
    pd.DataFrame([row]).to_csv(f, mode="a", header=not f.exists(), index=False)


def archive_current(version: str) -> None:
    C.ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    for src in (C.MODEL_FILE, C.METADATA_FILE, C.BASELINE_FILE):
        if src.exists():
            shutil.copy2(src, C.ARCHIVE_DIR / f"{src.stem}_{version}{src.suffix}")


def retrain(force: bool = False, dry_run: bool = False, use_mlflow: bool = True, model_kind: str | None = None) -> dict:
    champ = joblib.load(C.MODEL_FILE)
    meta = {k: v for k, v in champ.items() if k != "model"}
    history = store.read_history()
    report = None
    if not force:
        report = run_monitoring(send_alerts=False)
    trigger, new_days = decide_trigger(meta, history, force, report)
    result = {"checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "trigger": trigger,
              "new_days": new_days, "champion_version": meta.get("model_version")}
    if trigger is None:
        result["decision"] = "no_trigger"
        print(f"No retraining trigger (new days since training: {new_days}).")
        return result
    print(f"Trigger: {trigger} | new days since champion training end: {new_days}")

    kind = model_kind or KIND_BY_LABEL.get(meta.get("model_name"), "xgb")
    data = build_training_frame(history.assign(Promo_Coverage=float("nan")))
    n_hold = min(C.HOLDOUT_DAYS, int((data["Date"] > pd.Timestamp(meta["trained_through"])).sum()))
    if n_hold >= C.MIN_EVAL_POINTS:
        train_part, hold = data.iloc[:-n_hold], data.iloc[-n_hold:]
        challenger = make_estimator(kind).fit(train_part[C.FEATURES], train_part[C.TARGET])
        m_new = regression_metrics(hold[C.TARGET], challenger.predict(hold[C.FEATURES]))
        m_old = regression_metrics(hold[C.TARGET], champ["model"].predict(hold[C.FEATURES]))
        critical = bool(report and report["status"] == "CRITICAL")
        margin = 0.0 if critical else C.PROMOTE_MARGIN
        promote = m_new["RMSE"] <= m_old["RMSE"] * (1 - margin)
        result.update(holdout_days=n_hold, champion_rmse=m_old["RMSE"], challenger_rmse=m_new["RMSE"],
                      champion_wape=m_old["WAPE (%)"], challenger_wape=m_new["WAPE (%)"])
        print(f"Hold-out {n_hold} d | champion RMSE {m_old['RMSE']:,.0f} (WAPE {m_old['WAPE (%)']:.2f}%) vs "
              f"challenger RMSE {m_new['RMSE']:,.0f} (WAPE {m_new['WAPE (%)']:.2f}%) -> promote={promote}")
    elif force:
        print(f"Only {n_hold} unseen days - skipping the comparison because --force was used.")
        promote, m_old, m_new = True, {}, {}
    else:
        result["decision"] = "insufficient_holdout"
        print(f"Only {n_hold} unseen days; need {C.MIN_EVAL_POINTS} for a fair champion/challenger test.")
        return result

    if use_mlflow:
        import mlflow
        mlflow.set_tracking_uri(C.MLFLOW_TRACKING_URI)
        mlflow.set_experiment(C.MLFLOW_EXPERIMENT)
        with mlflow.start_run(run_name=f"retrain-evaluation-{result['checked_at']}"):
            mlflow.set_tags({"stage": "retrain-evaluation", "trigger": trigger, "promoted": str(promote)})
            for k, v in m_old.items():
                mlflow.log_metric(f"champion_holdout_{k.split(' ')[0]}", v)
            for k, v in m_new.items():
                mlflow.log_metric(f"challenger_holdout_{k.split(' ')[0]}", v)

    if not promote or dry_run:
        result["decision"] = "kept_champion" if not promote else "dry_run_would_promote"
        log_retrain(result)
        print("Champion kept." if not promote else "Dry run: would promote the challenger.")
        return result

    archive_current(str(meta.get("model_version", "old")))
    out = train(data, kind, use_mlflow=use_mlflow, save=True, tags={"stage": "retrain", "trigger": trigger}, alias="champion",
                baseline_metrics=m_new or None)
    result.update(decision="promoted", new_version=out["meta"]["model_version"], run_id=out["run_id"])
    log_retrain(result)
    print("Promoted new champion:", out["meta"]["model_version"])
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--model", choices=list(MODEL_LABELS))
    a = ap.parse_args()
    res = retrain(a.force, a.dry_run, not a.no_mlflow, a.model)
    print(json.dumps(res, indent=2, default=str))
    sys.exit(0)
