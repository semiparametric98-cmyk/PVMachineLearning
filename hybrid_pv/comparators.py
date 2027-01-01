"""Comparison models and their search ranges (Table 3 of the article).

All settings are selected by leave-one-day-out validation within the training data.
"""
from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from statsmodels.tsa.statespace.sarimax import SARIMAX
from xgboost import XGBRegressor

from .data import PREDICTORS, RESPONSE
from .model import LGBM_GRID, day_folds, mae, make_lgbm, physical_power
from .validation import as_records, rmse, split

product = itertools.product


def standardized(model):
    return make_pipeline(StandardScaler(), model)


class ScaledResponse:
    """Standardize the response; with several models, average their predictions."""

    def __init__(self, *models):
        self.models = models

    def fit(self, X, y):
        self.mean, self.std = y.mean(), y.std()
        for m in self.models:
            m.fit(X, (y - self.mean) / self.std)
        return self

    def predict(self, X):
        return self.mean + self.std * np.mean([m.predict(X) for m in self.models], 0)


# --------------------------------------------------------------------------
# Machine learning models
# --------------------------------------------------------------------------
GRID = {
    "MLR": [()],
    # hidden neurons per layer
    "MLP": [(1,), (2,), (3,), (4,), (5,), (2, 1), (2, 2), (3, 2), (4, 2), (5, 2),
            (3, 3), (4, 3), (5, 3)],
    # C, gamma, epsilon
    "SVR": list(product([0.01, 0.1, 1, 10, 100], [1e-4, 1e-3, 0.01, 0.1, 1],
                        [1e-4, 1e-3, 0.01, 0.05, 1])),
    # pruning parameter, maximum depth
    "DT": list(product([1e-4, 0.001, 0.01, 0.05, 0.1, 0.3, 1, 2], [5])),
    # maximum depth, learning rate, trees
    "GBR": list(product(range(1, 9), [0.05], [50, 100, 200, 300])),
    "XGBoost": list(product([2, 3, 4], [0.01, 0.025, 0.05, 0.1], [50, 75, 100])),
    "LightGBM": list(product([2, 3, 4, 5], [0.01, 0.025, 0.75], [50, 100, 200, 300])),
    # size setting (basis size = max(s - 2, 2) + 2), ridge penalty
    "GAM": list(product([3, 4, 5, 6, 7, 8, 10], [0.01, 0.1, 1, 10, 100])),
    # gamma, noise variance
    "GPR": list(product([1e-4, 1e-3, 0.01, 0.1], [0.01, 0.1, 0.3, 1])),
}
BOOSTING = ("GBR", "XGBoost", "LightGBM")


def build(name, h):
    if name == "MLR":
        return standardized(LinearRegression())
    if name == "MLP":
        return ScaledResponse(*[standardized(MLPRegressor(
            hidden_layer_sizes=h, activation="logistic", solver="lbfgs", alpha=1e-3,
            max_iter=500, random_state=i)) for i in range(3)])
    if name == "SVR":
        return standardized(SVR(C=h[0], gamma=h[1], epsilon=h[2], max_iter=200000))
    if name == "DT":
        return DecisionTreeRegressor(ccp_alpha=h[0], max_depth=h[1], random_state=0)
    if name == "GBR":
        return GradientBoostingRegressor(max_depth=h[0], learning_rate=h[1], n_estimators=h[2],
                                         min_samples_leaf=5, random_state=0)
    if name == "XGBoost":
        return XGBRegressor(max_depth=h[0], learning_rate=h[1], n_estimators=h[2], n_jobs=1,
                            random_state=0)
    if name == "LightGBM":
        return LGBMRegressor(max_depth=h[0], learning_rate=h[1], n_estimators=h[2],
                             num_leaves=2 ** h[0], n_jobs=1, verbose=-1, random_state=0)
    if name == "GAM":
        return make_pipeline(
            StandardScaler(),
            SplineTransformer(n_knots=max(h[0] - 2, 2), degree=3, knots="quantile",
                              extrapolation="linear"),
            StandardScaler(), Ridge(h[1]))
    if name == "GPR":
        return ScaledResponse(standardized(GaussianProcessRegressor(
            RBF(1 / np.sqrt(2 * h[0])), alpha=h[1], optimizer=None)))
    raise ValueError(f"Unknown model: {name}")


def _staged(name, model, X, tree_counts):
    """Predictions for several numbers of trees from a single fit."""
    if name == "GBR":
        stages = list(model.staged_predict(X))
        return [stages[k - 1] for k in tree_counts]
    if name == "XGBoost":
        return [model.predict(X, iteration_range=(0, k)) for k in tree_counts]
    return [model.predict(X, num_iteration=k) for k in tree_counts]


def tune(name, train, y):
    """Grid search with day-wise validation; returns the setting with the lowest RMSE."""
    X, best = train[PREDICTORS].values, (np.inf, None)
    folds = [(train.day != g).values for g in np.unique(train.day)]
    groups = [(h,) for h in GRID[name]]
    if name in BOOSTING:
        groups = [tuple(v) for _, v in itertools.groupby(GRID[name], key=lambda h: h[:2])]
    for group in groups:
        p = np.zeros((len(group), len(train)))
        for m in folds:
            model = build(name, group[-1]).fit(X[m], y[m])
            p[:, ~m] = (_staged(name, model, X[~m], [h[2] for h in group])
                        if len(group) > 1 else model.predict(X[~m]))
        for h, v in zip(group, p):
            if rmse(y, v) < best[0] - 1e-12:
                best = (rmse(y, v), h)
    return best[1]


def fit_predict_ml(name, train, y, test):
    h = tune(name, train, y)
    return build(name, h).fit(train[PREDICTORS].values, y).predict(test[PREDICTORS].values), h


# SVR and LightGBM are also tuned with the MAE, as LightGBM is in the hybrid method.
MAE_TUNED = {
    "SVR": (list(product([1, 10, 100], [0.03, 0.1, 0.3])),
            lambda h: standardized(SVR(C=h[0], gamma=h[1], epsilon=0.2, max_iter=200000))),
    "LightGBM": (LGBM_GRID, make_lgbm),
}


def fit_predict_mae_tuned(name, train, y, test):
    candidates, make = MAE_TUNED[name]
    X, folds = train[PREDICTORS].values, day_folds(train.day.values)

    def cv_error(h):
        p = np.zeros(len(y))
        for i, j in folds:
            p[j] = make(h).fit(X[i], y[i]).predict(X[j])
        return mae(y, p)

    h = min(candidates, key=cv_error)
    return make(h).fit(X, y).predict(test[PREDICTORS].values), h


# --------------------------------------------------------------------------
# Regression models
# --------------------------------------------------------------------------
def physics_only(train, y, test):
    k = ((train.irradiance * (train.t_cool - train.air_temp)).sum()
         / (train.irradiance ** 2).sum())
    P0 = physical_power(train, k)
    return (P0 * y).sum() / (P0 ** 2).sum() * physical_power(test, k)


def time_series_regression(train, y, test):
    """Weather predictors, hour trend, and indicators for periods of the day."""
    periods = ((10, 11), (11, 12), (12, 13), (13, 14), (14, 15), (15, 24))

    def design(q):
        dummies = [((q.hour >= a) & (q.hour < b)).values.astype(float) for a, b in periods]
        return np.column_stack([q[PREDICTORS].values] + dummies)

    return standardized(LinearRegression()).fit(design(train), y).predict(design(test))


def fourier_regression(K, lam, train, y, test, weather=True):
    """Fourier series of the hour, with or without weather terms, without physics."""
    W = PREDICTORS[:3]
    mean, std = train[W].mean(), train[W].std()

    def design(q):
        waves = [f(2 * np.pi * j * q.hour.values / 12)
                 for j in range(1, K + 1) for f in (np.sin, np.cos)]
        return np.column_stack(([((q[W] - mean) / std).values] if weather else []) + waves)

    A, B = design(train), design(test)
    c = A.mean(0)
    A, B = A - c, B - c
    penalty = np.r_[np.zeros(3 if weather else 0), lam * np.repeat(np.arange(1, K + 1) ** 4.0, 2)]
    coef = np.linalg.lstsq(np.vstack([A, np.diag(np.sqrt(penalty))]),
                           np.r_[y - y.mean(), np.zeros(len(penalty))], rcond=None)[0]
    return y.mean() + B @ coef


def select_setting(candidates, train, y, f):
    """Setting with the lowest day-wise RMSE, and its out-of-fold predictions."""
    results = []
    for c in candidates:
        v = np.zeros(len(train))
        for g in np.unique(train.day):
            m = (train.day != g).values
            v[~m] = f(c, train[m], y[m], train[~m])
        results.append((rmse(y, v), c, v))
    return min(results, key=lambda q: q[0])[1:]


# --------------------------------------------------------------------------
# One-step-ahead time series models (previous measured power only, no weather)
# --------------------------------------------------------------------------
def _series(q):
    return [g[RESPONSE].values for _, g in q.groupby("day", sort=True)]


def exponential_smoothing(params, series, start, holt):
    alpha, beta, out = params[0], (params[1] if holt else 0), []
    for y in series:
        level, trend, f = start, 0.0, []
        for v in y:
            f.append(level + trend)
            new = level + trend + alpha * (v - level - trend)
            trend = trend + beta * (new - level - trend) if holt else 0.0
            level = new
        out.append(np.array(f))
    return np.concatenate(out)


def arima(order, train, test, start):
    """ARIMA fitted jointly to all days; long gaps of missing values separate the days."""
    differenced, gap = order[1], np.full(200, np.nan)
    mu = 0.0 if differenced else np.concatenate(train).mean()
    z = np.concatenate([np.r_[v - mu, gap] for v in train])
    fitted = SARIMAX(z, order=order, trend="n",
                     initialization="approximate_diffuse" if differenced else "stationary",
                     enforce_stationarity=not differenced).fit(disp=0, maxiter=80)
    out = []
    for v in test:
        f = np.array(fitted.apply(v - mu).predict()) + mu
        f[0] = start
        out.append(np.clip(f, -5, 40))
    return np.concatenate(out)


def time_series_models(train, test):
    A, B = _series(train), _series(test)
    y, start = np.concatenate(A), np.mean([v[0] for v in A])
    out = [("Naive", np.concatenate([np.r_[start, v[:-1]] for v in B]), "")]

    candidates = [((a,), False) for a in np.arange(0.05, 1.01, 0.05)]
    candidates += [(p, True) for p in product(np.arange(0.1, 1.01, 0.1),
                                              [0.01, 0.05, 0.1, 0.2, 0.3])]
    p, holt = min(candidates, key=lambda q: rmse(y, exponential_smoothing(q[0], A, start, q[1])))
    out.append(("Exponential smoothing", exponential_smoothing(p, B, start, holt),
                ("Holt " if holt else "Simple ") + str(np.round(p, 2))))

    best = (np.inf, None)
    for order in product((0, 1, 2), (0, 1), (0, 1, 2)):
        if order[0] + order[2] == 0:
            continue
        try:
            e = rmse(y, np.concatenate([arima(order, A[:i] + A[i + 1:], [A[i]], start)
                                        for i in range(len(A))]))
        except Exception:  # an order that cannot be estimated is not a candidate
            continue
        if e < best[0]:
            best = (e, order)
    out.append(("ARIMA", arima(best[1], A, B, start), best[1]))
    return out


# --------------------------------------------------------------------------
# Jobs: each job trains one group of models for one validation split
# --------------------------------------------------------------------------
JOBS = ["MLP", "GBR", "Unpenalized Fourier", "Penalized Fourier", "SVR", "LightGBM", "XGBoost",
        "Regression and time series", "SVR (MAE-tuned)", "LightGBM (MAE-tuned)",
        "MLR", "DT", "GAM", "GPR"]


def run_job(job, data, scheme, test_days) -> pd.DataFrame:
    warnings.filterwarnings("ignore")
    train, test = split(data, test_days)
    y, rows = train[RESPONSE].values, []
    if job == "Regression and time series":
        rows = time_series_models(train, test)
        rows += [("Time series regression", time_series_regression(train, y, test), ""),
                 ("Physics only", physics_only(train, y, test), "")]
        K, _ = select_setting([1, 2, 3, 4], train, y,
                              lambda K, u, v, w: fourier_regression(K, 0, u, v, w, False))
        rows.append(("Fourier (hour only)",
                     fourier_regression(K, 0, train, y, test, False), f"K={K}"))
    elif job in GRID:
        p, h = fit_predict_ml(job, train, y, test)
        rows = [(job, p, h)]
    elif job.endswith("(MAE-tuned)"):
        p, h = fit_predict_mae_tuned(job.split()[0], train, y, test)
        rows = [(job, p, h)]
    else:  # Fourier series with weather terms, without physics, plus ML on the residuals
        if job == "Penalized Fourier":
            candidates = [0.001, 0.01, 0.1, 1, 10, 100, 1000, 1e4]
            def f(c, u, v, w): return fourier_regression(4, c, u, v, w)
        else:
            candidates = [1, 2, 3, 4]
            def f(c, u, v, w): return fourier_regression(c, 0, u, v, w)
        c, out_of_fold = select_setting(candidates, train, y, f)
        base, corrections = f(c, train, y, test), []
        rows.append((job, base, c))
        for name in BOOSTING:
            p, h = fit_predict_ml(name, train, y - out_of_fold, test)
            corrections.append(p)
            rows.append((f"{job} + {name}", base + p, h))
        rows.append((f"{job} + ML ensemble", base + np.mean(corrections, 0),
                     "mean of GBR, XGBoost, LightGBM"))
    return pd.concat([as_records(scheme, m, test, p, h) for m, p, h in rows])


def hyperparameter_table() -> pd.DataFrame:
    """Search ranges of the machine learning models, read from the code above."""
    names = {"MLP": ("hidden neurons",), "SVR": ("C", "gamma", "epsilon"),
             "DT": ("pruning parameter", "maximum depth"),
             "GAM": ("basis size", "ridge penalty"), "GPR": ("gamma", "noise variance"),
             **{b: ("maximum depth", "learning rate", "trees") for b in BOOSTING}}

    def values(v):
        return ", ".join(f"{x:g}" if isinstance(x, (int, float)) else str(x)
                         for x in sorted(set(v)))

    rows = []
    for m, grid in GRID.items():
        if m == "MLR":
            text = "none"
        elif m == "MLP":
            text = "hidden neurons: " + ", ".join(str(h) for h in grid)
        else:
            cols = [[h[i] for h in grid] for i in range(len(names[m]))]
            if m == "GAM":
                cols[0] = [max(s - 2, 2) + 2 for s in cols[0]]
            text = "; ".join(f"{n}: {values(c)}" for n, c in zip(names[m], cols))
        rows.append((m, text, len(grid), "none" if m == "MLR" else "lowest RMSE"))
    for m, cols in (("SVR", ("C", "gamma")), ("LightGBM", ("maximum depth", "trees", "loss"))):
        grid = MAE_TUNED[m][0]
        text = "; ".join(f"{n}: {values([h[i] for h in grid])}" for i, n in enumerate(cols))
        rows.append((f"{m} (MAE-tuned)", text, len(grid), "lowest MAE"))
    return pd.DataFrame(rows, columns=["model", "search range", "candidates", "criterion"])
