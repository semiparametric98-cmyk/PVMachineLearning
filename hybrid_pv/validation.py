"""Error measures, validation schemes, and the sign-permutation test."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from .data import RESPONSE
from .model import HybridPVModel

DAYS = [f"Day {i}" for i in range(1, 7)]
LODO, CHRONO = "leave-one-day-out", "chronological"
SCHEMES = [(LODO, [d]) for d in DAYS] + [(CHRONO, DAYS[4:])]  # (scheme, test days)

ABLATION = {
    "Full method": {},
    "Without LightGBM": dict(lgbm=False),
    "Without Fourier series": dict(fourier=False),
    "Without penalty": dict(penalty=False),
    "Without robust weights": dict(robust=False),
    "Without bagging": dict(bagging=False),
    "Without temperature term": dict(beta=0.0),
}


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def scores(y, p) -> dict:
    """RMSE (W), MAE (W), R2, MAPE (%), and sMAPE (%)."""
    y, p = np.asarray(y), np.asarray(p)
    e = y - p
    return dict(
        RMSE=np.sqrt((e ** 2).mean()),
        MAE=np.abs(e).mean(),
        R2=1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum(),
        MAPE=(100 * np.abs(e) / y).mean(),
        sMAPE=(200 * np.abs(e) / (y + np.abs(p))).mean(),
    )


def split(d: pd.DataFrame, test_days):
    is_test = d.day.isin(test_days)
    return d[~is_test].reset_index(drop=True), d[is_test].reset_index(drop=True)


def as_records(scheme, model, test, prediction, setting="") -> pd.DataFrame:
    return pd.DataFrame(dict(
        scheme=scheme, model=model, day=test.day, time=test.time, irradiance=test.irradiance,
        measured=test[RESPONSE], predicted=prediction, setting=str(setting)))


def evaluate_hybrid(name, options, data, scheme, test_days) -> pd.DataFrame:
    """Train the hybrid model without the test days and predict them."""
    train, test = split(data, test_days)
    m = HybridPVModel(**options).fit(train)
    return as_records(scheme, name, test, m.predict(test),
                      f"K={m.n_harmonics_}, lambda={m.lambda_:g}")


def summarize(predictions: pd.DataFrame) -> pd.DataFrame:
    groups = predictions.groupby(["scheme", "model"])
    return pd.DataFrame({k: scores(g.measured, g.predicted) for k, g in groups}
                        ).T.rename_axis(["scheme", "model"])


def sign_permutation_p(x) -> float:
    """Exact two-sided sign-permutation test (64 cases for six days)."""
    x = np.asarray(x)
    signs = np.array(list(itertools.product([1, -1], repeat=len(x))))
    return float((np.abs(signs @ x) >= abs(x.sum()) - 1e-12).mean())


def holm(p) -> np.ndarray:
    """Holm-adjusted p-values, for p sorted in ascending order."""
    p = np.asarray(p)
    return np.minimum(1, np.maximum.accumulate(p * np.arange(len(p), 0, -1)))
