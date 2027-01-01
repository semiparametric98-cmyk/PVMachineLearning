"""Reproduce the tables and Figures 3 to 10 of the article.

    python scripts/run_analysis.py --smoke              # hybrid model only
    python scripts/run_analysis.py --output outputs     # everything

The full simulation is run separately with run_simulation.py. Here, the archived
simulation runs are only summarized.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hybrid_pv import analysis, comparators, explain, figures, simulation  # noqa: E402
from hybrid_pv.data import (PREDICTORS, RESPONSE, consistency_flags, load_dataset,  # noqa: E402
                            two_panel_dataset)
from hybrid_pv.model import HybridPVModel, PowerInterval  # noqa: E402
from hybrid_pv.validation import (ABLATION, DAYS, LODO, SCHEMES, evaluate_hybrid, holm,  # noqa: E402
                                  rmse, sign_permutation_p, split, summarize)

HYBRID = "Proposed method"
JOBS_216 = ["SVR", "LightGBM", "SVR (MAE-tuned)", "LightGBM (MAE-tuned)",
            "Regression and time series", "MLR"]
MODELS_216 = [HYBRID, "Physics only", "SVR", "SVR (MAE-tuned)", "LightGBM",
              "LightGBM (MAE-tuned)", "Time series regression", "MLR"]


def threshold_split(factor, day, data_all) -> pd.DataFrame:
    """One split of the sensitivity analysis of the consistency threshold."""
    d = data_all if factor is None else data_all[consistency_flags(data_all, factor) == ""]
    train, test = split(d, [day])
    y = train[RESPONSE].values
    return pd.DataFrame({
        "threshold": "none" if factor is None else f"{factor:g}", "measured": test[RESPONSE],
        HYBRID: HybridPVModel(n_bootstrap=50).fit(train).predict(test),
        "LightGBM (MAE-tuned)": comparators.fit_predict_mae_tuned("LightGBM", train, y, test)[0],
        "SVR (MAE-tuned)": comparators.fit_predict_mae_tuned("SVR", train, y, test)[0],
        "SVR": comparators.fit_predict_ml("SVR", train, y, test)[0]})


def shapley_split(day, data) -> pd.DataFrame:
    train, test = split(data, [day])
    return explain.shapley_table(HybridPVModel().fit(train), train, test)


def paired_tests(predictions) -> pd.DataFrame:
    """Sign-permutation tests on the daily MAE, with Holm adjustment."""
    q = predictions[predictions.scheme == LODO]
    daily = (q.assign(ae=(q.measured - q.predicted).abs())
             .pivot_table(index="day", columns="model", values="ae"))
    rows = []
    for m in ["Physics only", "SVR", "SVR (MAE-tuned)", "LightGBM", "LightGBM (MAE-tuned)",
              "Penalized Fourier + ML ensemble", "XGBoost", "MLR"]:
        diff = (daily[m] - daily[HYBRID]).values
        rows.append((m, diff.mean(), int((diff > 0).sum()), sign_permutation_p(diff)))
    t = pd.DataFrame(rows, columns=["comparator", "mae_reduction_W", "days_better_of_6", "p"])
    t = t.sort_values("p", kind="stable")
    t["p_holm"] = holm(t.p)
    return t


def interval_coverage(q) -> pd.Series:
    """Coverage of the 90 % interval, with the interval width set without the test day."""
    covered = {}
    for day in DAYS:
        other, test = q[q.day != day], q[q.day == day]
        lo, hi = PowerInterval(other.measured, other.predicted).quantiles_
        z = (test.measured - test.predicted) / PowerInterval.scale(test.predicted)
        covered[day] = z.between(lo, hi)
    out = {d: 100 * v.mean() for d, v in covered.items()}
    out["All days"] = 100 * pd.concat(covered.values()).mean()
    return pd.Series(out, name="coverage_pct").rename_axis("day")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default="outputs", help="output folder")
    parser.add_argument("--workers", type=int, default=-1, help="parallel processes (-1: all)")
    parser.add_argument("--smoke", action="store_true", help="evaluate the hybrid model only")
    args = parser.parse_args()
    tables, plots = Path(args.output) / "results", Path(args.output) / "figures"
    start = time.time()

    def log(text):
        print(f"[{time.time() - start:6.0f} s] {text}", flush=True)

    data, data_all = load_dataset(), load_dataset(checked=False)
    log(f"{len(data_all)} observations, {len(data)} after the consistency check")

    run = Parallel(n_jobs=args.workers)
    hybrid = pd.concat(run(delayed(evaluate_hybrid)(HYBRID, {}, data, *s) for s in SCHEMES))
    print(summarize(hybrid).round(3).to_string())
    if args.smoke:
        return

    tables.mkdir(parents=True, exist_ok=True)
    plots.mkdir(parents=True, exist_ok=True)

    def save(table, name, index=True):
        table.to_csv(tables / name, index=index, float_format="%.6g")

    data_all.to_csv(tables / "dataset_216_flagged.csv", index=False, float_format="%.8g")

    # Correlation analysis and comparison of the two panels
    correlation = analysis.correlation_table(data)
    save(correlation, "correlation.csv")
    panels = two_panel_dataset(data)
    by_day = analysis.panels_by_day(panels)
    save(by_day.rename_axis("day"), "table_2_panels_by_day.csv")
    save(analysis.panels_by_period(panels).rename_axis("period"), "panels_by_period.csv")
    d6 = by_day.iloc[:6]
    save(pd.DataFrame({"quantity": ["temperature", "power"],
                       "p": [sign_permutation_p(d6.temp_drop),
                             sign_permutation_p(d6.power_cool - d6.power_ref)]}),
         "panel_sign_tests.csv", index=False)
    figures.figure_3_data(data_all, plots)
    figures.figure_4_correlation(correlation, plots)
    figures.figure_5_panels(panels, plots)
    log("correlation and two-panel comparison done")

    # Comparison of all models
    save(comparators.hyperparameter_table(), "table_3_search_ranges.csv", index=False)
    predictions = pd.concat([hybrid] + run(
        delayed(comparators.run_job)(j, data, *s) for j in comparators.JOBS for s in SCHEMES))
    metrics = summarize(predictions)
    save(predictions, "predictions_all_models.csv", index=False)
    save(metrics.sort_values(["scheme", "RMSE"], ascending=[False, True]),
         "table_4_model_comparison.csv")
    save(paired_tests(predictions), "paired_tests.csv", index=False)
    figures.figure_6_comparison(metrics, predictions, plots)
    log("model comparison done")

    # Ablation, 216 observations, and consistency threshold
    ablation = {}
    for name, d in (("201", data), ("216", data_all)):
        ablation[name] = summarize(pd.concat(run(
            delayed(evaluate_hybrid)(n, o, d, *s) for n, o in ABLATION.items() for s in SCHEMES)))
    save(pd.concat(ablation, names=["observations"]), "table_5_ablation.csv")
    p216 = pd.concat(
        run(delayed(evaluate_hybrid)(HYBRID, {}, data_all, *s) for s in SCHEMES)
        + run(delayed(comparators.run_job)(j, data_all, *s) for j in JOBS_216 for s in SCHEMES))
    m216 = summarize(p216)
    save(pd.concat({"201": metrics.loc[LODO].loc[MODELS_216], "216": m216.loc[LODO].loc[MODELS_216]},
                   names=["observations"]), "table_6_201_vs_216.csv")
    r = pd.concat(run(delayed(threshold_split)(f, d, data_all)
                      for f in (1.5, 2.0, 3.0, None) for d in DAYS))
    models = [c for c in r.columns if c not in ("threshold", "measured")]
    save(pd.DataFrame({k: {"n": len(g), **{m: rmse(g.measured, g[m]) for m in models}}
                       for k, g in r.groupby("threshold")}).T.rename_axis("threshold"),
         "threshold_sensitivity_rmse.csv")
    log("ablation and sensitivity analyses done")

    # Shapley values
    shap = pd.concat(run(delayed(shapley_split)(d, data) for d in DAYS), ignore_index=True)
    total = shap.base_value + shap[[f"shap_{x}" for x in PREDICTORS]].sum(axis=1)
    assert np.abs(total - shap.predicted).max() < 1e-9, "Shapley values must sum to the prediction"
    save(shap, "shapley_values.csv", index=False)
    save(explain.importance(shap), "shapley_importance.csv")
    figures.figure_7_shapley(shap, explain.importance(shap), plots)
    log("Shapley values done")

    # Thermal gain and current loss
    physical = analysis.physical_table(panels)
    save(physical, "table_7_gain_and_loss.csv")
    figures.figure_8_gain_and_loss(panels, physical, plots)

    # Simulation summary (archived runs)
    sim = pd.read_csv(ROOT / "results" / "simulation_runs.csv")
    save(simulation.reduction_vs_best_ml(sim).rename(index=simulation.CONDITIONS),
         "table_8_simulation_reduction.csv")
    figures.figure_9_simulation(sim, plots)

    # Prediction intervals and artificial days
    q = hybrid[hybrid.scheme == LODO]
    save(interval_coverage(q), "interval_coverage.csv")
    model, interval, forecasts = HybridPVModel().fit(data), PowerInterval(q.measured, q.predicted), {}
    for name, weather in figures.artificial_days(data).items():
        p = np.maximum(model.predict(weather), 0)
        lower, upper = interval(p)
        forecasts[name] = weather.assign(predicted=p, lower_90=lower, upper_90=upper)
    save(pd.DataFrame({n: {"energy_Wh": np.trapezoid(f.predicted, f.hour),
                           "peak_W": f.predicted.max()} for n, f in forecasts.items()}
                      ).T.rename_axis("day_type"), "artificial_day_energy.csv")
    figures.figure_10_prediction(forecasts, plots)
    log(f"finished; output written to {args.output}")


if __name__ == "__main__":
    main()
