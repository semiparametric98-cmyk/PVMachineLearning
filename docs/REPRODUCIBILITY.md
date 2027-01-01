# Reproducibility notes

## Environment

The archived results were produced on Linux with Python 3.13 and the package versions in `requirements.txt`: NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1, scikit-learn 1.10.0, LightGBM 4.7.0, XGBoost 3.5.0, statsmodels 0.15.0, and Matplotlib 3.11.2. Other versions or operating systems may change the results slightly. XGBoost is the most sensitive to its version.

## Settings of the proposed method

| Setting | Value |
|---|---|
| Panel area | 0.326 m × 0.279 m |
| Efficiency at 25 °C | 0.234 |
| Temperature coefficient of power | 0.0045 per °C |
| Number of harmonics *K* | 0 to 6, selected by GCV |
| Penalty *λ* | 0 and 10⁻⁵ to 10², in steps of a factor of 10, selected by GCV; weight *j*⁴ for harmonic *j* |
| Robust weights | Huber (1.345) for eight iterations, then Tukey biweight (4.685) |
| Bagging | 200 bootstrap samples of whole days |
| LightGBM | depth 2 or 4; 100 or 300 trees; squared or absolute error; learning rate 0.05; selected by day-wise MAE |

The sensitivity analysis of the consistency threshold uses 50 bootstrap samples, and the simulation uses 40.

## Random seeds

| Step | Seed |
|---|---|
| Bagging of the proposed method | 2026 |
| Bootstrap intervals and Shapley background sample | 1 |
| Simulation | (2027, replicate, condition) |
| Machine learning models | 0 (MLP: 0, 1, 2) |

## Steps

1. `python scripts/verify_archived_results.py` compares the archive with the article (a few seconds).
2. `python scripts/run_analysis.py --output outputs` reproduces Tables 2 to 7, Table 8 from the archived simulation runs, and Figures 3 to 10 (about 3 minutes on four CPU cores).
3. `python scripts/run_simulation.py --output outputs/results` repeats all 420 simulation cases and compares them with the archive (about 17 minutes on four CPU cores).

Figure 1 is a diagram and Figure 2 shows the experimental setup; neither is produced by the code.

## Expected headline results

- Proposed method, leave-one-day-out: RMSE 1.161 W, MAE 0.622 W, R² 0.922, MAPE 12.7%, sMAPE 12.4%
- Proposed method, chronological: RMSE 1.052 W, MAE 0.595 W, R² 0.955, MAPE 11.6%, sMAPE 11.9%
- Proposed method with 216 observations, leave-one-day-out: RMSE 2.03 W, R² 0.77
- Mean absolute Shapley values: irradiance 3.78 W, hour 0.10 W, relative humidity 0.09 W, air temperature 0.07 W
- Cooled panel relative to the reference panel: temperature −10.8 °C, current −10.0%, power −4.6%
- Simulation: lower RMSE than all five machine learning models in 38 of 42 cases
