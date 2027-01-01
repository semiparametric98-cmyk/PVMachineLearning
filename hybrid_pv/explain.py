"""Exact Shapley values for the four predictors."""
from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd

from .data import PREDICTORS
from .model import COMPONENTS


def exact_shapley(model, X, background):
    """Enumerate all 16 coalitions of the four predictors.

    Returns an array (observations, predictors, model components) and the base
    value per component. Absent predictors take the values of the background rows.
    """
    n, nb, value = len(X), len(background), {}
    for S in itertools.product((0, 1), repeat=4):
        Q = np.where(np.array(S, bool), np.repeat(X, nb, 0), np.tile(background, (n, 1)))
        parts = model.decompose(pd.DataFrame(Q, columns=PREDICTORS))
        value[S] = parts.reshape(n, nb, len(COMPONENTS)).mean(1)
    phi = np.zeros((n, 4, len(COMPONENTS)))
    for i in range(4):
        for S in value:
            if S[i] == 0:
                T, size = list(S), sum(S)
                T[i] = 1
                weight = math.factorial(size) * math.factorial(3 - size) / math.factorial(4)
                phi[:, i] += weight * (value[tuple(T)] - value[S])
    return phi, value[(0,) * 4]


def shapley_table(model, train, test, n_background: int = 100, seed: int = 1) -> pd.DataFrame:
    """Shapley values of the test observations, in total and per model component."""
    A = train[PREDICTORS].values.astype(float)
    background = A[np.random.default_rng(seed).choice(len(A), n_background, False)]
    phi, base = exact_shapley(model, test[PREDICTORS].values.astype(float), background)
    out = test[["day", "time"] + PREDICTORS + ["power_cool"]].copy()
    out["predicted"], out["base_value"] = model.predict(test), base.sum(1)
    for i, x in enumerate(PREDICTORS):
        out[f"shap_{x}"] = phi[:, i].sum(1)
        for j, c in enumerate(COMPONENTS):
            out[f"shap_{x}_{c}"] = phi[:, i, j]
    return out


def importance(table: pd.DataFrame) -> pd.DataFrame:
    """Mean absolute Shapley value (W) per predictor."""
    return pd.DataFrame({
        x: {"total": table[f"shap_{x}"].abs().mean(),
            **{c: table[f"shap_{x}_{c}"].abs().mean() for c in COMPONENTS}}
        for x in PREDICTORS}).T.rename_axis("predictor")
