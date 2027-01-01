"""Data preparation: input cleaning, consistency check, and two-panel data set."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "data" / "measurements_raw.csv"

PREDICTORS = ["irradiance", "air_temp", "humidity", "hour"]
RESPONSE = "power_cool"
CONSISTENCY_FACTOR = 2.0


def prepare_inputs(raw: pd.DataFrame) -> pd.DataFrame:
    """Clean the 218 raw records and return the 216 usable observations.

    1. Humidity above 100 % is a misplaced decimal separator and is divided by 10.
    2. Missing irradiance and humidity are interpolated in time within the day.
    3. Records with a reference-panel current above 2 A are dropped, because this
       value is not physically possible for a panel of this size.

    The response (voltage x current of the cooled panel) is never altered.
    """
    d = raw.copy()
    d["hour"] = d.time.str[:2].astype(int) + d.time.str[3:5].astype(int) / 60
    d.loc[d.humidity > 100, "humidity"] /= 10
    for column in ("irradiance", "humidity"):
        for _, g in d.groupby("day"):
            known = g[column].notna()
            d.loc[g.index[~known], column] = np.interp(
                g.hour[~known], g.hour[known], g[column][known]
            )
    d = d[d.i_ref <= 2].reset_index(drop=True)
    d["power_cool"] = d.v_cool * d.i_cool
    d["power_ref"] = d.v_ref * d.i_ref

    # Equivalent irradiance: panel currents converted to W/m2 with a median scale.
    ok = (d.irradiance > 200) & (d.i_ref > 0.05) & (d.i_cool > 0.03)
    d["irradiance_eq_ref"] = np.median((d.irradiance / d.i_ref)[ok]) * d.i_ref
    d["irradiance_eq_cool"] = np.median((d.irradiance / d.i_cool)[ok]) * d.i_cool
    return d


def _disagree(a, b, factor):
    """True where two values differ by more than the given factor."""
    return np.abs(np.log(np.maximum(a, 1) / np.maximum(b, 1))) > np.log(factor)


def consistency_flags(d: pd.DataFrame, factor: float = CONSISTENCY_FACTOR) -> np.ndarray:
    """Name the sensor that disagrees with the two others ('' if consistent)."""
    g, g_ref, g_cool = d.irradiance, d.irradiance_eq_ref, d.irradiance_eq_cool
    pyr_ref = _disagree(g, g_ref, factor)
    ref_cool = _disagree(g_cool, g_ref, factor)
    pyr_cool = _disagree(g, g_cool, factor)
    return np.where(
        ref_cool & pyr_cool & ~pyr_ref,
        "cooled-panel current",
        np.where(pyr_ref & pyr_cool & ~ref_cool, "pyranometer", ""),
    )


def load_dataset(checked: bool = True, path=RAW_FILE) -> pd.DataFrame:
    """Return the 201 checked observations, or all 216 with ``checked=False``."""
    d = prepare_inputs(pd.read_csv(path))
    d["flag"] = consistency_flags(d)
    return d[d.flag == ""].reset_index(drop=True) if checked else d


def two_panel_dataset(data: pd.DataFrame) -> pd.DataFrame:
    """Data for the comparison of the two panels.

    Where the reference-panel voltage exceeds its open-circuit voltage, which is
    not physically possible, both values are replaced by interpolation in time
    within the day. The column ``ref_voltage_imputed`` marks these observations.
    """
    q = data.sort_values(["day", "hour"]).copy()
    q["ref_voltage_imputed"] = q.v_ref > q.voc_ref
    q.loc[q.ref_voltage_imputed, ["v_ref", "voc_ref"]] = np.nan
    for _, g in q.groupby("day"):
        for c in ("v_ref", "voc_ref"):
            known = g[c].notna()
            q.loc[g.index, c] = np.interp(g.hour, g.hour[known], g[c][known])
    q["power_ref"] = q.v_ref * q.i_ref
    q["temp_drop"] = q.t_ref - q.t_cool
    return q
