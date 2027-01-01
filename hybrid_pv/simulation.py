"""Simulated weather and power for seven conditions and 3 to 365 training days."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from xgboost import XGBRegressor

from .comparators import (MAE_TUNED, ScaledResponse, fourier_regression, physics_only, product,
                          standardized)
from .data import PREDICTORS
from .model import EFFICIENCY, PANEL_AREA, TEMP_COEFF, HybridPVModel, day_folds
from .validation import rmse

CONDITIONS = {
    1: "Correct physical model", 2: "Smooth daily pattern",
    3: "Daily pattern, noisy sensors", 4: "Sharp morning shade",
    5: "Daily pattern with extra loss when humid", 6: "Inaccurate physical model",
    7: "Daily pattern, no irradiance misreadings",
}
TRAINING_DAYS = (3, 6, 12, 30, 90, 365)
READINGS_PER_DAY, N_REPLICATES, N_BOOTSTRAP = 28, 10, 40
ML_MODELS = ["MLR", "SVR", "LightGBM", "MLP", "XGBoost"]
ABLATION = {"Without Fourier series": dict(fourier=False), "Without penalty": dict(penalty=False),
            "Without robust weights": dict(robust=False), "Without LightGBM": dict(lgbm=False)}


def true_power(q, condition):
    """True power. Conditions 4, 5, and 6 violate the assumptions of the hybrid method."""
    h, RH = q.hour.values, q.humidity.values
    G, Ta = q.irradiance.values, q.air_temp.values
    f, beta = np.full(len(q), 0.73), TEMP_COEFF
    if condition in (2, 3, 5, 6, 7):
        f = f * (1 + 0.12 * np.cos(2 * np.pi * (h - 12.5) / 9))
    if condition == 4:
        f = f * np.where(h < 10.5, 0.75, 1.0)
    if condition == 5:
        f = f * (1 - 0.25 / (1 + np.exp(-(RH - 60) / 2)) * (G > 300))
    if condition == 6:
        f = f * (1 + 0.08 * np.log(np.maximum(G, 20) / 1000))
        beta = 0.0065
    return f * G * PANEL_AREA * EFFICIENCY * (1 - beta * (Ta + 0.004 * G - 25))


def simulate(n_days, condition, rng, noise_free=False) -> pd.DataFrame:
    """Simulate days with passing clouds; add measurement errors unless ``noise_free``."""
    N, shape = READINGS_PER_DAY, (n_days, READINGS_PER_DAY)
    h = np.tile(np.linspace(9, 16, N), (n_days, 1))
    sky = np.sin(np.pi * (h - 6) / 12)

    def clearness(is_clear):
        return np.clip(np.where(is_clear, rng.normal(0.9, 0.06, is_clear.shape),
                                rng.normal(0.25, 0.1, is_clear.shape)), 0.05, 1.05)

    clear = np.zeros(shape, bool)
    clear[:, 0] = rng.random(n_days) < 0.4
    for i in range(1, N):
        clear[:, i] = np.where(rng.random(n_days) < 0.6, clear[:, i - 1], rng.random(n_days) < 0.4)
    G = 1000 * sky * clearness(clear)
    Ta = (28 + rng.normal(0, 1.5, (n_days, 1)) + 5 * np.sin(np.pi * (h - 8) / 12)
          + rng.normal(0, 0.8, shape))
    RH = np.clip(105 - 1.5 * Ta + rng.normal(0, 5, shape), 35, 95)
    q = pd.DataFrame(dict(day=np.repeat(np.arange(n_days), N), hour=h.ravel(),
                          irradiance=G.ravel(), air_temp=Ta.ravel(), humidity=RH.ravel()))
    q["t_cool"] = q.air_temp + 0.004 * q.irradiance + rng.normal(0, 1.5, len(q))
    q["true_power"] = true_power(q, condition)
    q["power_cool"] = q.true_power
    if not noise_free:
        # share of gross irradiance errors, noise of irradiance, noise of power
        gross, sd_g, sd_y = {3: (0.30, 0.06, 0.10), 7: (0, 0.03, 0.05)}.get(
            condition, (0.13, 0.03, 0.05))
        wrong = rng.random(shape) < gross
        q["irradiance"] = (np.where(wrong, 1000 * sky * clearness(rng.random(shape) < 0.4), G)
                           * np.exp(rng.normal(0, sd_g, shape))).ravel()
        q["power_cool"] *= np.exp(np.repeat(rng.normal(0, 0.03, n_days), N)
                                  + rng.normal(0, sd_y, len(q)))
    return q


CANDIDATES = {
    "MLR": ([0], lambda h: standardized(LinearRegression())),
    "SVR": MAE_TUNED["SVR"],
    "LightGBM": MAE_TUNED["LightGBM"],
    "MLP": ([0.1, 1, 10], lambda h: ScaledResponse(standardized(MLPRegressor(
        hidden_layer_sizes=(16,), activation="tanh", alpha=h, solver="lbfgs", max_iter=300,
        random_state=0)))),
    "XGBoost": (list(product([2, 4], [100, 300], ["reg:squarederror", "reg:absoluteerror"])),
                lambda h: XGBRegressor(objective=h[2], max_depth=h[0], n_estimators=h[1],
                                       learning_rate=0.05, n_jobs=1, random_state=0)),
}


def fit_predict(name, train, y, test):
    """Machine learning model tuned with the MAE on at most 30 training days."""
    candidates, make = CANDIDATES[name]
    X, folds = train[PREDICTORS].values, day_folds(train.day.values)

    def cv_error(h):
        return np.concatenate([np.abs(y[j] - make(h).fit(X[i], y[i]).predict(X[j]))
                               for i, j in folds]).mean()

    h = candidates[0] if len(candidates) == 1 else min(candidates, key=cv_error)
    return make(h).fit(X, y).predict(test[PREDICTORS].values)


def fourier_lightgbm(train, y, test):
    """Penalized Fourier regression with LightGBM on the residuals, without physics."""
    folds, best = day_folds(train.day.values), (np.inf, None, None)
    for lam in [0.001, 0.01, 0.1, 1, 10, 100, 1000, 1e4]:
        v = np.full(len(train), np.nan)
        for i, j in folds:
            v[j] = fourier_regression(4, lam, train[i], y[i], train[j])
        e = np.nanmean(np.abs(y - v))
        if e < best[0]:
            best = (e, lam, v)
    _, lam, v = best
    ok = np.isfinite(v)
    return (fourier_regression(4, lam, train, y, test)
            + fit_predict("LightGBM", train[ok].reset_index(drop=True), (y - v)[ok], test))


def run_replicate(replicate, condition, training_days=TRAINING_DAYS) -> pd.DataFrame:
    """RMSE against the true power on 20 new days, for each number of training days."""
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng([2027, replicate, condition])
    pool, test = simulate(365, condition, rng), simulate(20, condition, rng, noise_free=True)
    rows = []
    for n_days in training_days:
        train = pool[pool.day < n_days].reset_index(drop=True)
        y = train.power_cool.values

        def hybrid(**options):
            return HybridPVModel(n_bootstrap=N_BOOTSTRAP, **options).fit(train).predict(test)

        p = {"Proposed method": hybrid(), "Physics only": physics_only(train, y, test),
             "Fourier + LightGBM (no physics)": fourier_lightgbm(train, y, test),
             **{n: fit_predict(n, train, y, test) for n in CANDIDATES},
             **{n: hybrid(**o) for n, o in ABLATION.items()}}
        rows.append(dict(condition=condition, training_days=n_days, replicate=replicate,
                         **{n: round(rmse(test.true_power, v), 4) for n, v in p.items()}))
    return pd.DataFrame(rows)


def mean_rmse(sim) -> pd.DataFrame:
    return sim.groupby(["condition", "training_days"])[
        [c for c in sim.columns if c not in ("condition", "training_days", "replicate")]].mean()


def reduction_vs_best_ml(sim) -> pd.DataFrame:
    """Reduction in RMSE relative to the best machine learning model (%), Table 8."""
    m = mean_rmse(sim)
    table = 100 * (1 - m["Proposed method"] / m[ML_MODELS].min(axis=1))
    return table.unstack("training_days")
