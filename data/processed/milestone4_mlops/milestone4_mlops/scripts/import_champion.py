"""Plug your Milestone 3 model into this project.

    python scripts/import_champion.py                       # finds ../data/processed/final_sales_model.pkl
    python scripts/import_champion.py --pkl /path/to/final_sales_model.pkl

Needs (besides the pkl):  data/rossmann_milestone2_features.csv   (your Milestone 2 export)

It will
  * validate that the model's feature list matches the project's feature pipeline,
  * copy the model to models/final_sales_model.pkl (+ metadata json),
  * build the drift / performance baseline (models/baseline_stats.json) from your data,
  * seed data/history.csv (the live history used by the API),
  * register the model in MLflow with alias "champion".
Only scikit-learn-style models (Ridge, Random Forest, Gradient Boosting, XGBoost) are supported - these are the
models Milestone 3 saves as `final_sales_model.pkl`. ETS / SARIMAX / LSTM are saved differently.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib
import pandas as pd

from src import config as C
from src.io_utils import read_m2
from src.train import load_data, log_to_mlflow, make_baseline_stats

ap = argparse.ArgumentParser()
ap.add_argument("--pkl", help="Milestone 3 final_sales_model.pkl (default: <repo>/data/processed/final_sales_model.pkl)")
ap.add_argument("--no-mlflow", action="store_true")
a = ap.parse_args()

pkl = a.pkl or next((str(p) for p in C.M3_MODEL_CANDIDATES if p.exists()), None)
if not pkl:
    sys.exit("final_sales_model.pkl not found - pass --pkl path/to/final_sales_model.pkl")
print("Importing", pkl)
obj = joblib.load(pkl)
if not (isinstance(obj, dict) and "model" in obj):
    sys.exit("Expected the Milestone 3 format: a dict with a 'model' key (joblib.dump({'model': est, **meta}, ...)).")
if obj.get("model_kind", "sk") != "sk":
    sys.exit(f"model_kind={obj.get('model_kind')!r} is not supported here (only scikit-learn-style models).")
model, meta = obj["model"], {k: v for k, v in obj.items() if k != "model"}
if list(meta.get("features", C.FEATURES)) != C.FEATURES:
    sys.exit("The model's features differ from src/config.py FEATURES:\n"
             f"  model  : {meta.get('features')}\n  project: {C.FEATURES}\nUpdate config.FEATURES / src/features.py first.")

data = load_data()
meta.setdefault("model_name", type(model).__name__)
meta.setdefault("trained_through", str(data["Date"].max().date()))
meta.setdefault("model_version", meta["trained_through"])
meta.setdefault("n_training_days", int(len(data)))
meta.setdefault("hyperparameters", {})
meta.setdefault("validation_metrics", {})
meta.setdefault("naive_test_metrics", {})
meta["features"] = C.FEATURES
meta["baseline_source"] = "milestone3_test_block"
if not meta.get("test_metrics"):
    sys.exit("The pkl has no 'test_metrics' (Milestone 3 writes them). They are the monitoring baseline.")

baseline = make_baseline_stats(data, meta["test_metrics"])
C.MODELS_DIR.mkdir(exist_ok=True)
joblib.dump({"model": model, **meta}, C.MODEL_FILE)
C.METADATA_FILE.write_text(json.dumps(meta, indent=2, default=str))
C.BASELINE_FILE.write_text(json.dumps(baseline))
raw = read_m2(C.M2_FILE)[["Date", "Total_Sales", "Open_Stores", "Open_Promo_Stores"]]
raw.to_csv(C.HISTORY_FILE, index=False)
print(f"Imported {meta['model_name']} | history seeded with {len(raw)} days | baseline WAPE "
      f"{meta['test_metrics'].get('WAPE (%)', float('nan')):.2f}%")

if not a.no_mlflow:
    run_id = log_to_mlflow(model, meta, baseline, data[C.FEATURES], data[C.TARGET], "import-milestone3-model",
                           {"stage": "import"}, "champion")
    print("MLflow run:", run_id)
