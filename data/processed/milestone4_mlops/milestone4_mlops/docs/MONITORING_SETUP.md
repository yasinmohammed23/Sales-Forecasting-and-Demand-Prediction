# Monitoring Setup

How to track forecast accuracy, detect drift and retrain the model.

## 1. What is monitored

| Check | Compares | Method | Thresholds (`src/config.py`) |
|---|---|---|---|
| **Accuracy** | last 14 days of day-ahead forecasts vs actual sales | WAPE, RMSE, MAPE, bias | WARNING if WAPE > max(1.5 x baseline, 5 %); CRITICAL if WAPE > max(2 x baseline, 7.5 %); WARNING if \|bias\| > 5 % |
| **Open stores** | last 90 days vs the whole training history, trading days only | relative change of the mean | WARNING > 10 %, CRITICAL > 25 % |
| **Promotion days** | same | share of trading days with promotion (coverage > 50 %) | WARNING > 0.15, CRITICAL > 0.30 (absolute change) |
| **Closed days** | same | share of days with < 50 % of the usual stores open | WARNING > 0.10 (absolute change) |
| **Out-of-range inputs** | recent open / promo store counts vs the training min-max | share of days outside | WARNING if any, CRITICAL > 10 % of days |
| **Demand level** | covered by accuracy | bias (mean error as % of mean sales) | see above |

*Baseline* = WAPE on the hold-out test block measured when the model was trained (`models/baseline_stats.json`).
After a retrain the baseline is the champion/challenger hold-out WAPE.

Why these choices (validated on the real 942-day history, `python scripts/replay_monitoring.py`)
* The model is a **day-ahead** model, so only `horizon == 1` forecasts are scored against the baseline; multi-day
  forecasts are recursive and naturally less accurate.
* Only days **after the model's training end** are scored (the model has seen earlier days).
* **PSI / KS tests were tried first and rejected.** `Open_Stores` is almost constant (1109-1115 on normal days) and
  promotions are chain-wide (`Promo_Coverage` is about 0 or 1). PSI on `Open_Stores` exceeded 0.25 on all 55 windows
  tested, and PSI on the binary `Promo_Coverage` was always 0 (no information). The statistics above are
  interpretable and quiet on normal data.
* On real history: replaying the 60 unseen days after the validation block raised **no** accuracy or drift alert, and the
  drift scan over all 57 rolling 90-day windows flagged only the period with about 180 fewer open stores (about 935
  instead of about 1113 on weekdays) as a WARNING.
* Sales level is not tested on its own: the series trends and has yearly seasonality. Systematic over/under-forecasting
  (bias) is the signal that matters.

## 2. Data flow

```
 API /predict, /forecast ──► data/predictions_log.csv ─┐
 API /actuals (real sales) ─► data/history.csv ────────┼─► python -m src.monitoring ─► reports/monitoring_report.json
 models/baseline_stats.json ───────────────────────────┘                              reports/monitoring_history.csv
                                                                                       reports/alerts.log (+ webhook)
```

If the API has not logged enough forecasts (< 7 matched days) the monitor builds "shadow" day-ahead forecasts for
the days after the training end, so monitoring also works for batch-only use.

## 3. Running it

```bash
python -m src.monitoring            # exit code 0 = OK, 1 = WARNING, 2 = CRITICAL
python -m src.retrain               # monitoring + retrain only if a trigger fires
python -m src.retrain --dry-run     # evaluate the challenger, never replace the model
```

Schedule (pick one)
* **docker compose**: the `scheduler` service runs both daily.
* **cron** (Linux): `0 6 * * * cd /path/to/project && python -m src.monitoring; python -m src.retrain`
* **Windows Task Scheduler**: daily task running the same two commands.

## 4. Alerts

Every WARNING / CRITICAL is appended to `reports/alerts.log`. Set `ALERT_WEBHOOK_URL` (Slack / Teams / Discord
incoming webhook) to also receive a message. The dashboard's *Monitoring* tab shows the latest status, drift table,
WAPE history, alert log and retraining log.

## 5. Daily operating procedure

1. Each day POST yesterday's real numbers to `/actuals` (or append to `data/history.csv`).
2. The scheduler runs monitoring. On **WARNING**: look at the dashboard and the drift table (a store-closure period shows as an input-drift WARNING).
   On **CRITICAL**: check for a real business change (promotion policy, store closures, new stores, data errors).
3. A retrain is attempted automatically when a trigger fires (see below). Review `reports/retrain_log.csv`.

## 6. Retraining strategy

| Trigger | Rule |
|---|---|
| Schedule | >= 30 days since the champion's training end **and** >= 14 days of new actuals |
| Monitoring | accuracy CRITICAL, drift CRITICAL, or accuracy WARNING + drift WARNING together |
| Manual | `python -m src.retrain --force` (new promotion policy, new stores, new year of data) |

Champion / challenger
1. Hold-out = the most recent days (up to 30) that the deployed model has **not** seen.
2. Challenger = same model type, fitted on everything before the hold-out. Champion = the model currently deployed.
3. Promote if challenger RMSE is at least 2 % lower (parity is enough when monitoring is CRITICAL).
4. On promotion the old model, metadata and baseline are copied to `models/archive/`, the challenger is refitted on
   all data, saved, registered in MLflow (alias `champion`), and the API hot-reloads it (no restart).
5. **Rollback**: copy the files from `models/archive/` back to `models/` (or set the MLflow alias to a previous version).

Seasonality note: with a single year or two of history, the model has seen each season only once or twice. Plan a
manual `--force` retrain after each major seasonal event (e.g. Christmas) and review the hyper-parameters yearly.
