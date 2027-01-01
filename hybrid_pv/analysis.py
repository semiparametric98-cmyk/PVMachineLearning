"""Correlation analysis, comparison of the two panels, and thermal gain vs current loss."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .model import PANEL_AREA, TEMP_COEFF

WEATHER = {"irradiance": "Irradiance", "air_temp": "Air temperature",
           "humidity": "Relative humidity", "hour": "Hour of day"}
PERFORMANCE = {"power_cool": "Power", "i_cool": "Current", "v_cool": "Voltage",
               "t_cool": "Panel temp.", "efficiency": "Efficiency"}


# --------------------------------------------------------------------------
# Correlation
# --------------------------------------------------------------------------
def partial_correlation(d, x, y, control="irradiance"):
    r = d[[x, y, control]].corr().values
    return (r[0, 1] - r[0, 2] * r[1, 2]) / np.sqrt((1 - r[0, 2] ** 2) * (1 - r[1, 2] ** 2))


def correlation_table(data, n_boot=2000, seed=1) -> pd.DataFrame:
    """Pearson (95 % interval from a bootstrap of days), Spearman, and partial correlation."""
    d = data.copy()
    d["efficiency"] = 100 * d.power_cool / (d.irradiance * PANEL_AREA)
    rng, days, rows = np.random.default_rng(seed), [g for _, g in d.groupby("day")], []
    for y in PERFORMANCE:
        for x in WEATHER:
            pairs = [g[[x, y]].values.T for g in days]
            boot = [np.corrcoef(np.concatenate([pairs[j] for j in rng.choice(6, 6)], axis=1))[0, 1]
                    for _ in range(n_boot)]
            daily = [np.corrcoef(v)[0, 1] for v in pairs]
            rows.append(dict(
                performance=y, weather=x, pearson=d[x].corr(d[y]),
                lower_95=np.percentile(boot, 2.5), upper_95=np.percentile(boot, 97.5),
                spearman=d[x].corr(d[y], method="spearman"),
                daily_min=min(daily), daily_max=max(daily),
                partial_irradiance_fixed=(np.nan if x == "irradiance"
                                          else partial_correlation(d, x, y))))
    return pd.DataFrame(rows).set_index(["performance", "weather"])


# --------------------------------------------------------------------------
# Reference panel and cooled panel
# --------------------------------------------------------------------------
def panel_summary(q) -> pd.Series:
    return pd.Series({
        "n": len(q), "irradiance": q.irradiance.mean(),
        "t_ref": q.t_ref.mean(), "t_cool": q.t_cool.mean(),
        "temp_drop": q.temp_drop.mean(), "temp_drop_max": q.temp_drop.max(),
        "t_ref_sd": q.t_ref.std(), "t_cool_sd": q.t_cool.std(),
        "power_ref": q.power_ref.mean(), "power_cool": q.power_cool.mean(),
        "power_change_pct": 100 * (q.power_cool.sum() / q.power_ref.sum() - 1),
        "lower_power_pct_obs": 100 * (q.power_cool < q.power_ref).mean()})


def panels_by_day(panels) -> pd.DataFrame:
    rows = {n: panel_summary(q) for n, q in panels.groupby("day")}
    return pd.DataFrame(rows | {"All days": panel_summary(panels)}).T


def panels_by_period(panels) -> pd.DataFrame:
    period = pd.cut(panels.hour, [8, 10, 12, 14, 16.01], right=False,
                    labels=["08:00-10:00", "10:00-12:00", "12:00-14:00", "14:00-16:00"])
    return pd.DataFrame({n: panel_summary(q)
                         for n, q in panels.groupby(period, observed=True)}).T


# --------------------------------------------------------------------------
# Thermal gain and current loss
# --------------------------------------------------------------------------
def break_even_temp_drop(loss, t_ref=45.0, beta=TEMP_COEFF):
    """Temperature reduction (degC) at which the thermal gain offsets the current loss."""
    return loss / (1 - loss) * (1 - beta * (t_ref - 25)) / beta


def break_even_irradiance(loss, k_ref, k_cool, air_temp=32.0, beta=TEMP_COEFF):
    """Irradiance (W/m2) above which the cooled panel is expected to produce more power."""
    G = np.arange(1, 3001.0)
    ratio = ((1 - beta * (air_temp + k_cool * G - 25))
             / (1 - beta * (air_temp + k_ref * G - 25)) * (1 - loss))
    return G[np.argmax(ratio >= 1)] if (ratio >= 1).any() else np.nan


def physical_quantities(q) -> dict:
    G = q.irradiance
    k_ref, k_cool = [(G * (q[c] - q.air_temp)).sum() / (G ** 2).sum() for c in ("t_ref", "t_cool")]
    loss = 1 - np.median(q.i_cool / q.i_ref)
    expected = (q.power_ref * (1 - TEMP_COEFF * (q.t_cool - 25))
                / (1 - TEMP_COEFF * (q.t_ref - 25)))
    log_voc = np.log(q.voc_cool / q.voc_ref)
    return {
        "Reduction in panel temperature (degC)": q.temp_drop.mean(),
        "Expected gain in power (%)": 100 * (expected.sum() / q.power_ref.sum() - 1),
        "Measured change in current (%)": 100 * (q.i_cool.sum() / q.i_ref.sum() - 1),
        "Measured change in power (%)": 100 * (q.power_cool.sum() / q.power_ref.sum() - 1),
        "Heating of the reference panel (degC per 100 W/m2)": 100 * k_ref,
        "Heating of the cooled panel (degC per 100 W/m2)": 100 * k_cool,
        "Temperature coefficient of open-circuit voltage (% per degC)":
            -100 * (log_voc * q.temp_drop).sum() / (q.temp_drop ** 2).sum(),
        "Median current loss (%)": 100 * loss,
        "Break-even temperature reduction (degC)": break_even_temp_drop(loss),
        "Break-even irradiance (W/m2)": break_even_irradiance(loss, k_ref, k_cool)}


def physical_table(panels, n_boot=1000, seed=1) -> pd.DataFrame:
    """Estimates with 95 % intervals from a bootstrap of whole days."""
    days, rng = {g: v for g, v in panels.groupby("day")}, np.random.default_rng(seed)
    boot = pd.DataFrame([
        physical_quantities(pd.concat([days[g] for g in rng.choice(list(days), len(days))]))
        for _ in range(n_boot)])
    return pd.DataFrame({"estimate": physical_quantities(panels), "lower_95": boot.quantile(0.025),
                         "upper_95": boot.quantile(0.975)}).rename_axis("quantity")
