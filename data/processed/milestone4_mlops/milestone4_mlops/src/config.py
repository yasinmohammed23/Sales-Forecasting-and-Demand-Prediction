"""Central configuration for the Milestone 4 MLOps pipeline.

Every path / threshold lives here so the API, dashboard, monitoring and
retraining scripts always agree with each other.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
ARCHIVE_DIR = MODELS_DIR / "archive"
REPORTS_DIR = ROOT / "reports"

# ---- files -----------------------------------------------------------------
# Milestone 2 export (your real data goes here; see README)
_M2_NAME = "rossmann_milestone2_features.csv"
# looked up in this project's data/ and in the repo layout used for Milestones 1-3 (<repo>/data/processed/)
M2_FILE = next((p for p in [DATA_DIR / _M2_NAME, ROOT.parent / "data" / "processed" / _M2_NAME,
                            DATA_DIR / "processed" / _M2_NAME] if p.exists()), DATA_DIR / _M2_NAME)
# where the Milestone 3 model may live (used by scripts/import_champion.py when --pkl is omitted)
M3_MODEL_CANDIDATES = [ROOT.parent / "data" / "processed" / "final_sales_model.pkl",
                       DATA_DIR / "processed" / "final_sales_model.pkl", MODELS_DIR / "m3_final_sales_model.pkl"]
# Live history used by the API (Date, Total_Sales, Open_Stores, Open_Promo_Stores)
HISTORY_FILE = DATA_DIR / "history.csv"
# Every forecast served by the API is appended here (used by monitoring)
PREDICTIONS_LOG = DATA_DIR / "predictions_log.csv"

MODEL_FILE = MODELS_DIR / "final_sales_model.pkl"        # same name as Milestone 3
METADATA_FILE = MODELS_DIR / "final_model_metadata.json"
BASELINE_FILE = MODELS_DIR / "baseline_stats.json"       # reference data for drift
MONITORING_REPORT = REPORTS_DIR / "monitoring_report.json"
MONITORING_HISTORY = REPORTS_DIR / "monitoring_history.csv"
ALERT_LOG = REPORTS_DIR / "alerts.log"

# ---- model / features (identical to Milestone 3) ---------------------------
TARGET = "Total_Sales"
CALENDAR = ["Year", "Month", "Quarter", "DayOfWeek", "DayOfYear", "IsWeekend",
            "Month_Sin", "Month_Cos", "DayOfWeek_Sin", "DayOfWeek_Cos"]
EXOG = ["Open_Stores", "Open_Promo_Stores", "Promo_Coverage"]
HISTORY = ["Lag_1", "Lag_7", "Lag_14", "Lag_30",
           "Rolling_Mean_7", "Rolling_Mean_30", "Rolling_Std_7"]
FEATURES = CALENDAR + EXOG + HISTORY        # 20 features, same order as the notebook
MIN_HISTORY_DAYS = 30                       # Lag_30 / Rolling_Mean_30 need 30 past days

# Best hyper-parameters found in Milestone 3 (XGBoost, RandomizedSearchCV, best CV RMSE)
XGB_PARAMS = dict(n_estimators=600, learning_rate=0.02, max_depth=6, subsample=0.85,
                  colsample_bytree=0.8, min_child_weight=5, reg_lambda=5.0)
SEED = 42

# ---- MLflow ----------------------------------------------------------------
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}")
MLFLOW_EXPERIMENT = "rossmann-sales-forecasting"
MLFLOW_MODEL_NAME = "rossmann-sales-forecaster"

# ---- evaluation split (same as Milestone 3) --------------------------------
VAL_DAYS = 60
TEST_DAYS = 60

# ---- monitoring thresholds -------------------------------------------------
MONITOR_WINDOW_DAYS = 14        # recent window evaluated against actuals
WAPE_WARN_RATIO = 1.5           # warn if recent WAPE > 1.5 x baseline WAPE
WAPE_CRIT_RATIO = 2.0           # critical if > 2 x baseline
WAPE_ABS_FLOOR = 5.0            # never alert below 5 % WAPE (baseline can be tiny)
BIAS_WARN_PCT = 5.0             # |mean error| above 5 % of mean sales = systematic bias
# input drift (recent window vs the whole training history). Chosen from the real data, where Open_Stores is almost
# constant (1109-1115 on normal days) and promotions are chain-wide (Promo_Coverage is ~0 or ~1): PSI/KS on such inputs
# give false alarms, so interpretable statistics are used instead.
TRADING_DAY_FRACTION = 0.5      # a "trading day" has >= 50 % of the typical weekday store count (excludes Sundays/holidays)
OPEN_STORES_SHIFT_WARN = 0.10   # relative change of mean open stores on trading days
OPEN_STORES_SHIFT_CRIT = 0.25
PROMO_SHARE_SHIFT_WARN = 0.15   # absolute change of the share of promotion days
PROMO_SHARE_SHIFT_CRIT = 0.30
CLOSED_SHARE_SHIFT_WARN = 0.10  # absolute change of the share of closed / near-closed days
OUT_OF_RANGE_CRIT = 0.10        # share of recent days outside the training range of open stores / promo stores
DRIFT_WINDOW_DAYS = 90          # recent window compared with the training reference
MIN_DRIFT_POINTS = 60
MIN_EVAL_POINTS = 7             # do not judge performance on fewer matched days

# ---- retraining strategy ---------------------------------------------------
RETRAIN_EVERY_DAYS = 30         # scheduled retrain
RETRAIN_MIN_NEW_DAYS = 14       # ... but only if at least this much new data exists
HOLDOUT_DAYS = 30               # champion / challenger comparison window
PROMOTE_MARGIN = 0.02           # challenger must be >= 2 % better (RMSE) to replace champion

# ---- alerts (optional) -----------------------------------------------------
ALERT_WEBHOOK_URL = os.getenv("ALERT_WEBHOOK_URL", "")   # Slack/Teams/Discord incoming webhook
