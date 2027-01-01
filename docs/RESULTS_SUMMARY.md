# Results summary

RMSE and MAE are in W; MAPE is in %.

## Contribution of each component (201 observations)

| Version | RMSE | MAE | MAPE | RMSE | MAE | MAPE |
|---|---:|---:|---:|---:|---:|---:|
| | **Leave-one-day-out** | | | **Chronological** | | |
| Full method | 1.161 | 0.622 | 12.7 | 1.052 | 0.595 | 11.6 |
| Without LightGBM | 1.188 | 0.720 | 18.6 | 1.136 | 0.689 | 16.1 |
| Without Fourier series | 1.168 | 0.610 | 12.3 | 1.033 | 0.524 | 10.0 |
| Without penalty | 1.172 | 0.635 | 13.3 | 1.065 | 0.592 | 11.9 |
| Without robust weights | 1.137 | 0.623 | 12.4 | 0.982 | 0.577 | 10.7 |
| Without bagging | 1.162 | 0.626 | 12.8 | 1.036 | 0.584 | 11.7 |
| Without temperature term | 1.164 | 0.620 | 12.5 | 1.069 | 0.586 | 11.4 |

LightGBM on the residuals reduced the MAE and MAPE. On these data, the Fourier series did not improve accuracy. In the simulation, removing it increased the RMSE when a smooth daily pattern was present.

## Effect of the consistency check (leave-one-day-out)

| Observations | RMSE | MAE | R² | MAPE |
|---:|---:|---:|---:|---:|
| 201 | 1.16 | 0.62 | 0.92 | 12.7 |
| 216 | 2.03 | 0.96 | 0.77 | 22.0 |

The higher R² with 201 observations is due largely to the data quality check and not to the method alone.

## Mean absolute Shapley values

| Predictor | W |
|---|---:|
| Irradiance | 3.78 |
| Hour | 0.10 |
| Relative humidity | 0.09 |
| Air temperature | 0.07 |

## Thermal gain and current loss

| Quantity | Estimate | 95% interval |
|---|---:|---:|
| Reduction in panel temperature (°C) | 10.8 | 7.1 to 14.9 |
| Expected gain in power (%) | 7.1 | 4.8 to 9.0 |
| Measured change in current (%) | −10.0 | −12.6 to −7.6 |
| Measured change in power (%) | −4.6 | −7.0 to −2.6 |
| Heating of the reference panel (°C per 100 W/m²) | 2.90 | 2.68 to 3.11 |
| Heating of the cooled panel (°C per 100 W/m²) | 0.41 | 0.15 to 0.69 |
| Temperature coefficient of open-circuit voltage (% per °C) | −0.31 | −0.33 to −0.29 |
| Median current loss (%) | 10.0 | 8.3 to 11.4 |
| Break-even temperature reduction (°C) | 22.5 | 18.4 to 25.9 |
| Break-even irradiance (W/m²) | 852 | 745 to 942 |

Intervals are from a bootstrap of whole days. The break-even values are calculated and have not been confirmed directly by measurement.

## Simulation: reduction in RMSE relative to the best machine learning model (%)

| Condition | 3 days | 6 days | 12 days | 30 days | 90 days | 365 days |
|---|---:|---:|---:|---:|---:|---:|
| Correct physical model | 47 | 47 | 39 | 31 | 21 | 7 |
| Smooth daily pattern | 62 | 48 | 49 | 48 | 38 | 32 |
| Daily pattern, noisy sensors | 50 | 48 | 38 | 30 | 7 | 2 |
| Sharp morning shade | 50 | 48 | 36 | 18 | −1 | −24 |
| Daily pattern with extra loss when humid | −3 | 23 | 24 | 24 | 1 | −19 |
| Inaccurate physical model | 40 | 46 | 33 | 22 | 12 | 2 |
| Daily pattern, no irradiance misreadings | 42 | 37 | 30 | 19 | 2 | 7 |

Negative values mean that the proposed method was worse.
