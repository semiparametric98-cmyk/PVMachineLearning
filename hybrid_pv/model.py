"""The hybrid Physics-Fourier-LightGBM model.

    P_hat = mean_b[ P0_b(G, Ta) * g_b(t) ] + r_hat(G, Ta, RH, h)

P0 is the physical power equation, g is a robust penalized Fourier series of the
hour of day averaged over bootstrap samples of days, and r_hat is LightGBM
trained on out-of-fold residuals.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from .data import PREDICTORS, RESPONSE

PANEL_AREA = 0.326 * 0.279  # m2
EFFICIENCY = 0.234          # at 25 degC
TEMP_COEFF = 0.0045         # per degC

LAMBDA_GRID = [0.0] + list(10.0 ** np.arange(-5, 3))
MAX_HARMONICS = 6
LGBM_GRID = list(itertools.product([2, 4], [100, 300], ["l2", "l1"]))  # depth, trees, loss

COMPONENTS = ["physics", "fourier", "lightgbm"]


def mae(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


# --------------------------------------------------------------------------
# Physical model
# --------------------------------------------------------------------------
def heating_coefficient(d: pd.DataFrame) -> float:
    """Rise of the cooled-panel temperature above air temperature per W/m2."""
    rise, g = d.t_cool.values - d.air_temp.values, d.irradiance.values
    bright = g > 200
    if bright.sum() > 10:
        return np.median(rise[bright] / g[bright])
    return (g * rise).sum() / (g ** 2).sum()


def physical_power(d: pd.DataFrame, k: float, beta: float = TEMP_COEFF) -> np.ndarray:
    """Baseline power P0 = G * A * eta * [1 - beta * (Ta + k G - 25)]."""
    g = d.irradiance.values
    return g * PANEL_AREA * EFFICIENCY * (1 - beta * (d.air_temp.values + k * g - 25))


# --------------------------------------------------------------------------
# Robust penalized Fourier series
# --------------------------------------------------------------------------
def fourier_basis(hour, n_harmonics: int):
    """Columns: constant, linear trend, cos(jt), sin(jt); penalty weights j^4."""
    t = 2 * np.pi * (hour - 6) / 12
    columns, penalty = [np.ones(len(t)), t / (2 * np.pi)], [0.0, 0.0]
    for j in range(1, n_harmonics + 1):
        columns += [np.cos(j * t), np.sin(j * t)]
        penalty += [j ** 4.0, j ** 4.0]
    return np.column_stack(columns), np.array(penalty)


def robust_weights(residual, step: int) -> np.ndarray:
    """Huber weights in the first eight iterations, Tukey biweight afterwards."""
    u = np.abs(residual) / (1.4826 * np.median(np.abs(residual)) + 1e-9)
    if step < 8:
        return np.minimum(1, 1.345 / np.maximum(u, 1e-9))
    return np.where(u < 4.685, (1 - (u / 4.685) ** 2) ** 2, 0)


def _solve(X, y, w, D):
    """Weighted ridge-type least squares with penalty D on the diagonal."""
    jitter = 1e-8 * np.r_[0, 0, np.ones(len(D))][: len(D)] + 1e-12  # numerical stability
    A = X.T @ (X * w[:, None]) / len(y) + np.diag(D + jitter)
    return np.linalg.solve(A, X.T @ (w * y) / len(y)), A


def fit_fourier(P0, B, penalty, y, lam, robust=True):
    """Fit g(t) in P = P0 * g(t) by iteratively reweighted least squares."""
    X, scale = P0[:, None] * B, np.sqrt(P0 + 1.0)
    coef = np.zeros(X.shape[1])
    coef[0] = np.median(y / np.maximum(P0, 0.5))
    w = None
    for step in range(30):
        w = (robust_weights((y - X @ coef) / scale, step) if robust else 1.0) / scale ** 2
        w = w / w.mean()
        new, _ = _solve(X, y, w, lam * penalty)
        change, coef = np.abs(new - coef).max(), new
        if change < 1e-6 and step > 9:
            break
    return coef, w


def select_by_gcv(P0, hour, y, lambdas=None, robust=True):
    """Select the number of harmonics K and the penalty lambda by GCV."""
    lambdas = LAMBDA_GRID if lambdas is None else lambdas
    B, p = fourier_basis(hour, 3)
    _, w = fit_fourier(P0, B, p, y, 0.01, robust)  # common weights for all candidates
    n, scores = len(y), {}
    for K in range(MAX_HARMONICS + 1):
        B, p = fourier_basis(hour, K)
        X = P0[:, None] * B
        for lam in lambdas if K else [0.0]:
            coef, A = _solve(X, y, w, lam * p)
            dof = np.trace(np.linalg.solve(A, X.T @ (X * w[:, None]) / n))
            scores[K, lam] = (w * (y - X @ coef) ** 2).mean() / (1 - dof / n) ** 2
    return min(scores, key=scores.get), scores


# --------------------------------------------------------------------------
# LightGBM on the residuals
# --------------------------------------------------------------------------
def make_lgbm(setting) -> LGBMRegressor:
    depth, trees, loss = setting
    return LGBMRegressor(
        objective=loss, max_depth=depth, num_leaves=2 ** depth, n_estimators=trees,
        learning_rate=0.05, n_jobs=1, verbose=-1, random_state=0,
    )


def day_folds(day, max_days: int = 30, k: int = 6):
    """Cross-validation folds made of whole days."""
    u = np.unique(day)[:max_days]
    k = min(k, len(u))
    return [
        (np.isin(day, u) & ~np.isin(day, u[i::k]), np.isin(day, u[i::k])) for i in range(k)
    ]


class HybridPVModel:
    """Hybrid Physics-Fourier-LightGBM model.

    Parameters
    ----------
    n_bootstrap : number of bootstrap samples of days (bagging).
    seed : random seed of the bootstrap.
    fourier, penalty, robust, bagging, lgbm : switches used in the ablation test.
    beta : temperature coefficient of the physical model (0 removes the term).

    ``fit`` needs the columns ``day``, ``irradiance``, ``air_temp``, ``humidity``,
    ``hour``, ``t_cool``, and ``power_cool``. ``predict`` needs only the four
    predictors.
    """

    def __init__(self, n_bootstrap=200, seed=2026, fourier=True, penalty=True,
                 robust=True, bagging=True, lgbm=True, beta=TEMP_COEFF):
        self.n_bootstrap, self.seed = n_bootstrap, seed
        self.fourier, self.penalty, self.robust = fourier, penalty, robust
        self.bagging, self.lgbm, self.beta = bagging, lgbm, beta

    def _basis(self, hour):
        B, p = fourier_basis(hour, self.n_harmonics_)
        return (B, p) if self.fourier else (B[:, :1], p[:1])

    def _fit_base(self, d, y):
        k = heating_coefficient(d)
        B, p = self._basis(d.hour.values)
        return k, fit_fourier(physical_power(d, k, self.beta), B, p, y,
                              self.lambda_, self.robust)[0]

    def _predict_base(self, member, d):
        k, coef = member
        return physical_power(d, k, self.beta) * (self._basis(d.hour.values)[0] @ coef)

    def fit(self, data: pd.DataFrame) -> "HybridPVModel":
        d = data.reset_index(drop=True)
        y, day = d[RESPONSE].values, d.day.values
        days = np.unique(day)

        # Step 1: select K and lambda by GCV.
        self.n_harmonics_, self.lambda_ = 0, 0.0
        if self.fourier:
            P0 = physical_power(d, heating_coefficient(d), self.beta)
            grid = LAMBDA_GRID if self.penalty else [0.0]
            (self.n_harmonics_, self.lambda_), _ = select_by_gcv(
                P0, d.hour.values, y, grid, self.robust)

        # Step 2: physics x Fourier on bootstrap samples of whole days.
        samples = [np.arange(len(d))]
        if self.bagging:
            rng = np.random.default_rng(self.seed)
            rows = {g: np.flatnonzero(day == g) for g in days}
            samples = [np.concatenate([rows[g] for g in rng.choice(days, len(days))])
                       for _ in range(self.n_bootstrap)]
        self.members_ = [self._fit_base(d.iloc[i], y[i]) for i in samples]
        # Mean level of g(t): separates the physical part from the hourly variation.
        self.mean_g_ = [(self._basis(d.hour.values)[0] @ c).mean() for _, c in self.members_]
        if not self.lgbm:
            return self

        # Step 3: residuals on days that were not used to fit the base model.
        out = np.full(len(d), np.nan)
        for train, test in day_folds(day):
            out[test] = self._predict_base(self._fit_base(d[train], y[train]), d[test])
        ok = np.isfinite(out)
        r, X = (y - out)[ok], d.loc[ok, PREDICTORS].values
        folds = day_folds(day[ok])

        # Step 4: tune LightGBM with day-wise validation, then fit on all residuals.
        def cv_error(setting):
            p = np.zeros(len(r))
            for train, test in folds:
                p[test] = make_lgbm(setting).fit(X[train], r[train]).predict(X[test])
            return mae(r, p)

        self.lgbm_setting_ = min(LGBM_GRID, key=cv_error)
        self.lgbm_ = make_lgbm(self.lgbm_setting_).fit(X, r)
        return self

    def decompose(self, d: pd.DataFrame) -> np.ndarray:
        """Contribution of physics, Fourier series, and LightGBM (three columns, W)."""
        B = self._basis(d.hour.values)[0]
        physics, fourier = np.zeros(len(d)), np.zeros(len(d))
        for (k, coef), level in zip(self.members_, self.mean_g_):
            P0 = physical_power(d, k, self.beta)
            physics += P0 * level
            fourier += P0 * (B @ coef - level)
        n = len(self.members_)
        correction = self.lgbm_.predict(d[PREDICTORS].values) if self.lgbm else np.zeros(len(d))
        return np.column_stack([physics / n, fourier / n, correction])

    def predict(self, d: pd.DataFrame) -> np.ndarray:
        """Predicted power of the cooled panel (W)."""
        return self.decompose(d).sum(1)


class PowerInterval:
    """Prediction interval from residuals on unseen days, scaled by sqrt(P + 1)."""

    def __init__(self, measured, predicted, level: float = 0.90):
        tail = (1 - level) / 2
        z = (np.asarray(measured) - np.asarray(predicted)) / self.scale(predicted)
        self.quantiles_ = np.quantile(z, [tail, 1 - tail])

    @staticmethod
    def scale(p):
        return np.sqrt(np.maximum(np.asarray(p), 0) + 1)

    def __call__(self, p):
        """Return the lower and upper limits for the predictions p."""
        lo, hi = self.quantiles_
        return np.maximum(p + lo * self.scale(p), 0), p + hi * self.scale(p)
