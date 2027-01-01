"""Predict the power of the cooled panel for given weather conditions.

    python scripts/predict.py --irradiance 700 --air-temp 32 --humidity 60 --hour 12
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hybrid_pv import PREDICTORS, HybridPVModel, PowerInterval, load_dataset  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--irradiance", type=float, default=700, help="W/m2")
    parser.add_argument("--air-temp", type=float, default=32, help="degC")
    parser.add_argument("--humidity", type=float, default=60, help="%%")
    parser.add_argument("--hour", type=float, default=12, help="decimal hour, local time")
    args = parser.parse_args()

    data = load_dataset()
    x = pd.DataFrame([{c: getattr(args, c) for c in PREDICTORS}])
    for c in PREDICTORS:
        lo, hi = data[c].min(), data[c].max()
        if not lo <= x[c].iloc[0] <= hi:
            print(f"Warning: {c} is outside the training range ({lo:.1f} to {hi:.1f}).")

    archived = pd.read_csv(ROOT / "results" / "predictions_all_models.csv")
    q = archived[(archived.scheme == "leave-one-day-out") & (archived.model == "Proposed method")]
    interval = PowerInterval(q.measured, q.predicted)

    physics, fourier, correction = HybridPVModel().fit(data).decompose(x)[0]
    p = max(physics + fourier + correction, 0)
    lower, upper = interval(p)
    print(f"Predicted power: {p:.2f} W (90% interval {lower:.2f} to {upper:.2f} W)")
    print(f"  physical model      {physics:+.2f} W")
    print(f"  Fourier series      {fourier:+.2f} W")
    print(f"  LightGBM correction {correction:+.2f} W")


if __name__ == "__main__":
    main()
