# Data dictionary

## `data/measurements_raw.csv`

One row per reading (218 records), as recorded. Empty cells are missing values.

| Column | Unit | Description |
|---|---|---|
| `day` | – | Measurement day, Day 1 to Day 6 (dates in `spraying_schedule.csv`) |
| `source_row` | – | Row number in the original spreadsheet of that day |
| `time` | – | Local time (WITA, UTC+8) |
| `irradiance` | W/m² | Global irradiance from the pyranometer, *G* |
| `air_temp` | °C | Air temperature, *T*ₐ |
| `humidity` | % | Relative humidity, *RH* |
| `wind_speed` | m/s | Wind speed (not used by the method) |
| `v_ref`, `i_ref` | V, A | Maximum-power voltage and current of the reference panel |
| `voc_ref` | V | Open-circuit voltage of the reference panel |
| `v_cool`, `i_cool` | V, A | Maximum-power voltage and current of the cooled panel |
| `voc_cool` | V | Open-circuit voltage of the cooled panel |
| `t_ref_1` … `t_ref_4`, `t_ref` | °C | Temperatures of the reference panel at up to four points, and their mean |
| `t_cool_1` … `t_cool_4`, `t_cool` | °C | Temperatures of the cooled panel at up to four points, and their mean |

## Preparation of the raw records

`hybrid_pv/data.py` applies the following steps. The response is not altered by any of them.

1. One humidity value above 100% (Day 2, 11:45, recorded as 536) is a misplaced decimal separator and is divided by 10.
2. Missing irradiance (Day 1, 11:35 and 12:35) and humidity (Day 1, 12:20) are interpolated in time within the day.
3. Two records with a reference-panel current above 2 A (Day 1, 11:30 and 11:40) are dropped, which leaves 216 observations.
4. The consistency check compares irradiance with the currents of the two panels and removes 15 observations in which one of the three differs from both others by more than a factor of two, which leaves 201 observations.

## Variables derived by the code

| Column | Unit | Description |
|---|---|---|
| `hour` | h | Time as a decimal hour, *h* |
| `power_cool` | W | Response: `v_cool` × `i_cool` |
| `power_ref` | W | `v_ref` × `i_ref` |
| `irradiance_eq_ref`, `irradiance_eq_cool` | W/m² | Panel currents converted to an equivalent irradiance |
| `flag` | – | Quantity that failed the consistency check; empty for the 201 observations kept |
| `temp_drop` | °C | `t_ref` − `t_cool` |
| `ref_voltage_imputed` | – | True for the three interpolated reference-panel voltages |

To train the model, `HybridPVModel.fit` needs `day`, `irradiance`, `air_temp`, `humidity`, `hour`, `t_cool`, and `power_cool`. For prediction, only `irradiance`, `air_temp`, `humidity`, and `hour` are needed.

## `results/`

| File | Content |
|---|---|
| `dataset_216_flagged.csv` | The 216 observations after preparation, with the result of the consistency check |
| `correlation.csv` | Pearson (with 95% interval), Spearman, and partial correlations (Fig. 4) |
| `table_2_panels_by_day.csv`, `panels_by_period.csv` | Means of the two panels by day (Table 2) and by period of the day |
| `panel_sign_tests.csv` | Exact sign-permutation tests on the six daily means |
| `table_3_search_ranges.csv` | Search ranges of the machine learning models (Table 3) |
| `predictions_all_models.csv` | Measured and predicted power for each test observation, model, and validation scheme |
| `table_4_model_comparison.csv` | Error measures of all models (Table 4) |
| `paired_tests.csv` | Sign-permutation tests on the daily MAE, with Holm adjustment |
| `table_5_ablation.csv` | Ablation test with 201 and 216 observations (Table 5) |
| `table_6_201_vs_216.csv` | Results with 201 and 216 observations (Table 6) |
| `threshold_sensitivity_rmse.csv` | RMSE (W) for different thresholds of the consistency check |
| `shapley_values.csv`, `shapley_importance.csv` | Shapley values per observation and mean absolute values (Fig. 7) |
| `table_7_gain_and_loss.csv` | Thermal gain, current loss, and break-even point (Table 7) |
| `simulation_runs.csv` | RMSE (W) against the true power for each condition, training size, and replicate |
| `table_8_simulation_reduction.csv` | Reduction in RMSE relative to the best machine learning model, in % (Table 8) |
| `interval_coverage.csv` | Coverage of the 90% prediction interval on unseen days, in % |
| `artificial_day_energy.csv` | Predicted energy and peak power for three artificial days (Fig. 10) |

### Simulated conditions

| `condition` | Description |
|---:|---|
| 1 | Correct physical model |
| 2 | Smooth daily pattern |
| 3 | Daily pattern, noisy sensors |
| 4 | Sharp morning shade |
| 5 | Daily pattern with extra loss when humid |
| 6 | Inaccurate physical model |
| 7 | Daily pattern, no irradiance misreadings |

The true power in the simulation is generated from the physical power equation multiplied by the factor of each condition. Conditions 4, 5, and 6 deliberately violate the assumptions of the proposed method.
