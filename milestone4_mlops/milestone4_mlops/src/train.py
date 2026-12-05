"""Train the sales-forecasting model and track everything with MLflow.

    python -m src.train                       # XGBoost with the Milestone 3 hyper-parameters
    python -m src.train --model gbr           # gbr | rf | ridge | xgb
    python -m src.train --no-mlflow           # skip tracking (quick test)

What it does (same protocol as Milestone 3):
  1. chronological split  train | validation (60 d) | test (60 d)
  2. fit on train       -> validation metrics
  3. refit on train+val -> test metrics (reported once)
  4. refit on ALL data  -> final model saved to models/final_sales_model.pkl
  5. log params, metrics, artifacts and the model to MLflow (+ registry alias "champion")
  6. save baseline statistics used later by monitoring (performance + drift reference)
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C
from .features import build_training_frame
from .io_utils import read_m2
from .metrics import regression_metrics


def make_estimator(kind: str):
    if kind == "xgb":
        from xgboost import XGBRegressor
        return XGBRegressor(random_state=C.SEED, n_jobs=1, objective="reg:squarederror", **C.XGB_PARAMS)
    if kind == "gbr":
        return GradientBoostingRegressor(random_state=C.SEED, n_estimators=150, learning_rate=0.05,
                                         max_depth=4, subsample=0.8)
    if kind == "rf":
        return RandomForestRegressor(random_state=C.SEED, n_estimators=150, max_depth=10,
                                     max_features=0.7, n_jobs=1)
    if kind == "ridge":
        return Pipeline([("scale", StandardScaler()), ("model", Ridge(alpha=31.62))])
    raise ValueError(f"unknown model kind: {kind}")


MODEL_LABELS = {"xgb": "XGBoost (Tuned)", "gbr": "Gradient Boosting (Tuned)",
                "rf": "Random Forest (Tuned)", "ridge": "Ridge"}


def split_indices(n: int, val_days=C.VAL_DAYS, test_days=C.TEST_DAYS):
    return n - val_days - test_days, n - test_days     # a = first val row, b = first test row


def make_baseline_stats(data: pd.DataFrame, metrics_test: dict) -> dict:
    """Reference for monitoring: expected accuracy (test metrics) + input statistics of the whole training history."""
    weekdays = data[data["DayOfWeek"] < 5]["Open_Stores"]
    thr = float(C.TRADING_DAY_FRACTION * weekdays.median())
    trading = data[data["Open_Stores"] >= thr]
    ref = {"trading_threshold": thr,
           "open_stores_mean": float(trading["Open_Stores"].mean()),
           "promo_share": float((trading["Promo_Coverage"] > 0.5).mean()),
           "closed_share": float((data["Open_Stores"] < thr).mean()),
           "ranges": {c: [float(data[c].min()), float(data[c].max())] for c in ("Open_Stores", "Open_Promo_Stores")},
           "n_days": int(len(data))}
    return {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "n_rows": int(len(data)), "reference": ref, "baseline_metrics": metrics_test}


def train(data: pd.DataFrame, kind: str = "xgb", use_mlflow: bool = True, save: bool = True,
          run_name: str | None = None, tags: dict | None = None, alias: str = "champion",
          baseline_metrics: dict | None = None) -> dict:
    X, y = data[C.FEATURES], data[C.TARGET].astype(float)
    dates = data["Date"]
    n = len(data)
    a, b = split_indices(n)
    base = make_estimator(kind)
    label = MODEL_LABELS[kind]
    t0 = time.time()

    est1 = clone(base).fit(X.iloc[:a], y.iloc[:a])                       # phase 1
    m_val = regression_metrics(y.iloc[a:b], est1.predict(X.iloc[a:b]))
    est2 = clone(base).fit(X.iloc[:b], y.iloc[:b])                       # phase 2
    p_test = est2.predict(X.iloc[b:])
    m_test = regression_metrics(y.iloc[b:], p_test)
    naive_test = regression_metrics(y.iloc[b:], data["Lag_7"].iloc[b:])  # seasonal-naive benchmark
    final = clone(base).fit(X, y)                                        # final: all data
    fit_seconds = time.time() - t0

    version = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    meta = {
        "model_name": label, "model_kind": "sk", "model_version": version, "target": C.TARGET,
        "features": C.FEATURES,
        "hyperparameters": final.get_params() if kind != "ridge" else {"alpha": 31.62},
        "task": "day-ahead (one-step-ahead) forecast of total daily sales",
        "trained_through": str(dates.iloc[-1].date()), "n_training_days": int(n),
        "split": {"train_end": str(dates.iloc[a - 1].date()), "val_end": str(dates.iloc[b - 1].date()),
                  "test_end": str(dates.iloc[n - 1].date())},
        "validation_metrics": m_val, "test_metrics": m_test, "naive_test_metrics": naive_test,
    }
    meta["hyperparameters"] = {k: str(v) for k, v in meta["hyperparameters"].items()}
    baseline = make_baseline_stats(data, m_test)
    if baseline_metrics:      # e.g. out-of-sample hold-out metrics measured during retraining
        baseline["baseline_metrics"] = baseline_metrics
        meta["baseline_source"] = "retrain_holdout"
    else:
        meta["baseline_source"] = "test_block"

    print(f"[{label}] val RMSE {m_val['RMSE']:,.0f} | test RMSE {m_test['RMSE']:,.0f} "
          f"| test WAPE {m_test['WAPE (%)']:.2f}% | naive WAPE {naive_test['WAPE (%)']:.2f}% | {fit_seconds:.0f}s")

    if save:
        C.MODELS_DIR.mkdir(exist_ok=True)
        joblib.dump({"model": final, **meta}, C.MODEL_FILE)
        C.METADATA_FILE.write_text(json.dumps(meta, indent=2, default=str))
        C.BASELINE_FILE.write_text(json.dumps(baseline))

    run_id = None
    if use_mlflow:
        run_id = log_to_mlflow(final, meta, baseline, X, y, run_name or f"train-{kind}-{version}", tags, alias)
    return {"model": final, "meta": meta, "baseline": baseline, "run_id": run_id}


def log_to_mlflow(model, meta, baseline, X, y, run_name, tags=None, alias="champion"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mlflow
    from mlflow.models import infer_signature
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(C.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(C.MLFLOW_EXPERIMENT)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags({"stage": "training", "model_kind": meta["model_name"], **(tags or {})})
        flat = {k: v for k, v in meta["hyperparameters"].items() if v not in ("None", "")}
        mlflow.log_params({f"hp_{k}": v for k, v in list(flat.items())[:90]})
        mlflow.log_params({"model_name": meta["model_name"], "n_features": len(C.FEATURES),
                           "n_training_days": meta["n_training_days"], "trained_through": meta["trained_through"],
                           "val_days": C.VAL_DAYS, "test_days": C.TEST_DAYS})
        for k, v in meta["validation_metrics"].items():
            mlflow.log_metric(f"val_{_k(k)}", v)
        for k, v in meta["test_metrics"].items():
            mlflow.log_metric(f"test_{_k(k)}", v)
        for k, v in meta["naive_test_metrics"].items():
            mlflow.log_metric(f"naive_test_{_k(k)}", v)

        # artifacts: metadata, baseline stats, feature list, feature importance
        mlflow.log_dict(meta, "model_metadata.json")
        mlflow.log_dict(baseline, "baseline_stats.json")
        mlflow.log_dict({"features": C.FEATURES}, "feature_list.json")
        est = model.steps[-1][1] if hasattr(model, "steps") else model
        if hasattr(est, "feature_importances_"):
            imp = pd.Series(est.feature_importances_, index=C.FEATURES).sort_values()
            fig, ax = plt.subplots(figsize=(8, 6))
            imp.plot.barh(ax=ax, color="#4C72B0")
            ax.set_title("Feature importance")
            fig.tight_layout()
            mlflow.log_figure(fig, "feature_importance.png")
            plt.close(fig)

        # model + registry (alias "champion" is what the API/retraining treat as production)
        sample = X.head(5)
        kw = dict(name="model", signature=infer_signature(sample, model.predict(sample)),
                  input_example=sample, registered_model_name=C.MLFLOW_MODEL_NAME)
        if type(est).__module__.startswith("xgboost"):        # XGBoost has its own MLflow flavor
            info = mlflow.xgboost.log_model(model, **kw)
        else:
            info = mlflow.sklearn.log_model(model, serialization_format="cloudpickle", **kw)
        try:
            client = MlflowClient()
            ver = info.registered_model_version
            client.set_registered_model_alias(C.MLFLOW_MODEL_NAME, alias, ver)
            mlflow.set_tag("registered_version", str(ver))
        except Exception as exc:  # registry is optional
            print("MLflow registry alias not set:", exc)
        return run.info.run_id


def _k(name: str) -> str:
    return name.replace(" (%)", "_pct").replace("2", "2").replace(" ", "_")


def load_data() -> pd.DataFrame:
    if not C.M2_FILE.exists():
        raise FileNotFoundError(f"{C.M2_FILE} not found. Copy your Milestone 2 export there "
                                f"(or run `python scripts/make_demo_data.py` for synthetic demo data).")
    return build_training_frame(read_m2(C.M2_FILE))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="xgb", choices=list(MODEL_LABELS))
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()
    out = train(load_data(), args.model, use_mlflow=not args.no_mlflow)
    if out["run_id"]:
        print("MLflow run:", out["run_id"], "| UI: mlflow ui --backend-store-uri", C.MLFLOW_TRACKING_URI)
    # seed the live history used by the API (only if it does not exist yet)
    if not C.HISTORY_FILE.exists():
        raw = read_m2(C.M2_FILE)[["Date", "Total_Sales", "Open_Stores", "Open_Promo_Stores"]]
        raw.to_csv(C.HISTORY_FILE, index=False)
        print("Seeded", C.HISTORY_FILE)
