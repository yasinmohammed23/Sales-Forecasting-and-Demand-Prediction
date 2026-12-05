"""Load / save the champion model and make predictions.

The pickle format is the same one Milestone 3 writes:
    joblib.dump({"model": fitted_estimator, "model_name": ..., "features": [...], ...}, "final_sales_model.pkl")
A bare scikit-learn / XGBoost estimator is accepted as well.
"""
from __future__ import annotations

import json
import threading

import joblib
import numpy as np
import pandas as pd

from .config import FEATURES, METADATA_FILE, MODEL_FILE


class ModelService:
    """Thread-safe model holder that reloads automatically when the .pkl changes
    (so a promoted model from the retraining job is served without restarting the API)."""

    def __init__(self, path=MODEL_FILE):
        self.path = path
        self._lock = threading.Lock()
        self._mtime = None
        self.model = None
        self.meta: dict = {}
        self.features: list[str] = list(FEATURES)

    def load(self):
        with self._lock:
            obj = joblib.load(self.path)
            if isinstance(obj, dict) and "model" in obj:
                self.model = obj["model"]
                self.meta = {k: v for k, v in obj.items() if k != "model"}
            else:
                self.model, self.meta = obj, {}
                if METADATA_FILE.exists():
                    self.meta = json.loads(METADATA_FILE.read_text())
            self.features = list(self.meta.get("features") or FEATURES)
            self._mtime = self.path.stat().st_mtime
        return self

    def reload_if_changed(self):
        if self.model is None or (self.path.exists() and self.path.stat().st_mtime != self._mtime):
            self.load()

    @property
    def version(self) -> str:
        return str(self.meta.get("model_version") or self.meta.get("trained_through") or "unknown")

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        self.reload_if_changed()
        return np.asarray(self.model.predict(X[self.features]), dtype=float)
