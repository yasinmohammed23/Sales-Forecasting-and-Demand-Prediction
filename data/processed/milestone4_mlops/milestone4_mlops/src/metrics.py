import numpy as np


def regression_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    err = y_true - y_pred
    mse = float(np.mean(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return {
        "MAE": float(np.mean(np.abs(err))),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "MAPE (%)": float(np.mean(np.abs(err / np.where(y_true == 0, np.nan, y_true))) * 100),
        "WAPE (%)": float(np.abs(err).sum() / np.abs(y_true).sum() * 100),
        "Bias (%)": float(err.mean() / y_true.mean() * 100),      # + = under-forecast
        "R2": float(1 - (err ** 2).sum() / ss_tot) if ss_tot > 0 else float("nan"),
    }
