"""Recompute the headline results from the archived files and compare them with the article.

    python scripts/verify_archived_results.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hybrid_pv import load_dataset  # noqa: E402
from hybrid_pv.analysis import panel_summary, physical_quantities  # noqa: E402
from hybrid_pv.data import two_panel_dataset  # noqa: E402
from hybrid_pv.explain import importance  # noqa: E402
from hybrid_pv.simulation import ML_MODELS, mean_rmse  # noqa: E402
from hybrid_pv.validation import CHRONO, LODO, summarize  # noqa: E402

RESULTS = ROOT / "results"


def main() -> int:
    metrics = summarize(pd.read_csv(RESULTS / "predictions_all_models.csv"))
    shap = importance(pd.read_csv(RESULTS / "shapley_values.csv")).total
    panels = two_panel_dataset(load_dataset())
    physical, summary = physical_quantities(panels), panel_summary(panels)
    m = mean_rmse(pd.read_csv(RESULTS / "simulation_runs.csv"))
    wins = m[ML_MODELS].gt(m["Proposed method"], axis=0).all(axis=1).sum()
    t6 = pd.read_csv(RESULTS / "table_6_201_vs_216.csv").set_index(["observations", "model"])
    r216 = t6.loc[(216, "Proposed method")]

    # (quantity, value from the archive, value in the article, decimals in the article)
    checks = [("Observations after the consistency check", len(panels), 201, 0),
              ("Observations before the check", len(load_dataset(checked=False)), 216, 0),
              ("Number of models compared", len(metrics.loc[LODO]), 28, 0)]
    for scheme, reported in ((LODO, (1.161, 0.622, 0.922, 12.7, 12.4)),
                             (CHRONO, (1.052, 0.595, 0.955, 11.6, 11.9))):
        for name, value in zip(("RMSE", "MAE", "R2", "MAPE", "sMAPE"), reported):
            checks.append((f"Proposed method, {scheme}, {name}",
                           metrics.loc[(scheme, "Proposed method"), name], value,
                           1 if "MAPE" in name else 3))
    checks += [
        ("SVR (MAE-tuned), chronological, RMSE",
         metrics.loc[(CHRONO, "SVR (MAE-tuned)"), "RMSE"], 1.01, 2),
        ("Proposed method, 216 observations, RMSE", r216.RMSE, 2.03, 2),
        ("Proposed method, 216 observations, R2", r216.R2, 0.77, 2),
        ("Mean |SHAP|, irradiance (W)", shap["irradiance"], 3.78, 2),
        ("Mean |SHAP|, hour (W)", shap["hour"], 0.10, 2),
        ("Mean |SHAP|, humidity (W)", shap["humidity"], 0.09, 2),
        ("Mean |SHAP|, air temperature (W)", shap["air_temp"], 0.07, 2),
        ("Reduction in panel temperature (degC)", summary["temp_drop"], 10.8, 1),
        ("Expected gain in power (%)", physical["Expected gain in power (%)"], 7.1, 1),
        ("Measured change in current (%)", physical["Measured change in current (%)"], -10.0, 1),
        ("Measured change in power (%)", physical["Measured change in power (%)"], -4.6, 1),
        ("Break-even irradiance (W/m2)", physical["Break-even irradiance (W/m2)"], 852, 0),
        ("Simulated cases won against all ML models (of 42)", wins, 38, 0),
    ]
    failed = 0
    for name, value, article, digits in checks:
        ok = abs(value - article) <= 0.5 * 10 ** -digits + 1e-9
        failed += not ok
        print(f"{'OK  ' if ok else 'DIFF'} {name:<52s} {value:10.3f}   article: {article}")
    print(f"\n{len(checks) - failed} of {len(checks)} values agree with the article.")
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
