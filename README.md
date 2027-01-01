# Hybrid Physics–Fourier–LightGBM Method for Water-Cooled Photovoltaic Power

**An Explainable Physics–Fourier–LightGBM Hybrid Method for Predicting Water-Cooled Photovoltaic Power from Small Datasets in a Tropical Rainforest Climate**

This repository contains the reference implementation, measured data, simulation runs, and archived results associated with the MethodsX manuscript of the same title.

![Workflow of the method](figures/figure_1_workflow.png)

## Method overview

The method predicts the power of a water-sprayed photovoltaic (PV) panel from four predictors: irradiance, air temperature, relative humidity, and hour of day. It combines:

- a physical power equation that provides the baseline prediction;
- a robust penalized Fourier series that corrects the baseline for the hour of day, with the number of harmonics and the penalty selected by generalized cross-validation;
- bagging over whole days (200 bootstrap samples);
- LightGBM trained on residuals from days not used for training;
- a 90% prediction interval; and
- exact Shapley values that attribute each prediction to the four predictors.

$$\widehat{P} = \frac{1}{B}\sum_{b=1}^{B} P_0^{(b)}(G, T_a)\,\widehat{g}^{(b)}(t) + \widehat{r}(G, T_a, RH, h)$$

A separate physical analysis compares the thermal gain of water spraying with the current loss observed in the cooled panel.

## Experimental design

Two PV panels, one reference and one water-cooled, were measured outdoors on six days between 19 and 26 July 2025 in Samarinda, East Kalimantan, Indonesia.

| Evaluation | Training data | Test data |
|---|---|---|
| Leave-one-day-out validation | five days | the remaining day, repeated for all six days (201 observations) |
| Chronological validation | Days 1–4 | Days 5 and 6 (58 observations) |
| Simulation | 3 to 365 days, seven conditions, ten replicates | 20 new days with known true power |

All settings of all models are selected within the training data.

## Headline results

Results on 201 observations; RMSE and MAE are in W.

| Model | RMSE | MAE | R² | MAPE (%) | RMSE | MAE | R² | MAPE (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| | **Leave-one-day-out** | | | | **Chronological** | | | |
| **Proposed method** | **1.16** | **0.62** | **0.92** | **12.7** | 1.05 | 0.59 | 0.96 | 11.6 |
| Physics only | 1.17 | 0.69 | 0.92 | 18.9 | 1.10 | 0.66 | 0.95 | 16.3 |
| SVR | 1.20 | 0.71 | 0.92 | 18.4 | 1.12 | 0.59 | 0.95 | 11.2 |
| SVR (MAE-tuned) | 1.34 | 0.86 | 0.90 | 31.7 | **1.01** | **0.55** | **0.96** | 11.6 |
| LightGBM | 1.32 | 0.89 | 0.90 | 23.3 | 1.38 | 0.97 | 0.92 | 18.2 |

- In leave-one-day-out validation, the proposed method had the lowest errors among the 28 models compared. The margin in RMSE over the next-best model was very small (1.161 versus 1.167 W).
- In chronological validation, support vector regression performed slightly better.
- With all 216 observations, including the 15 removed by the consistency check, the RMSE of the proposed method was 2.03 W and its R² was 0.77.
- In the simulation, the proposed method outperformed five machine learning models in 38 of 42 cases, with the greatest advantage when training data were scarce.
- The cooled panel was 10.8 °C cooler but produced 4.6% less power than the reference panel, because its current was 10.0% lower.

The complete tables are in [`results/`](results) and are summarized in [`docs/RESULTS_SUMMARY.md`](docs/RESULTS_SUMMARY.md).

## Repository structure

```text
├── hybrid_pv/                      Python package
│   ├── data.py                     data preparation and consistency check
│   ├── model.py                    hybrid model and prediction interval
│   ├── comparators.py              27 comparison models and their search ranges
│   ├── validation.py               validation schemes and error measures
│   ├── explain.py                  exact Shapley values
│   ├── analysis.py                 correlation, two-panel comparison, gain and loss
│   ├── simulation.py               simulated weather and power
│   └── figures.py                  Figures 3 to 10
├── scripts/
│   ├── verify_archived_results.py  compare the archive with the article
│   ├── run_analysis.py             reproduce the tables and figures
│   ├── run_simulation.py           reproduce the simulation runs
│   └── predict.py                  predict power for given weather
├── notebooks/
│   └── quick_start.ipynb           short worked example
├── data/
│   ├── measurements_raw.csv        218 records of both panels
│   └── spraying_schedule.csv       spraying and reading intervals per day
├── results/                        archived tables, predictions, and simulation runs
├── figures/                        figures of the article
├── docs/
│   ├── DATA_DICTIONARY.md
│   ├── REPRODUCIBILITY.md
│   └── RESULTS_SUMMARY.md
├── requirements.txt
├── environment.yml
├── CITATION.cff
├── LICENSE
└── SHA256SUMS.txt
```

## Installation

Python 3.13 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Alternatively:

```bash
conda env create -f environment.yml
conda activate hybrid-pv
```

On macOS, LightGBM and XGBoost also require OpenMP: `brew install libomp`.

## Quick verification of archived results

```bash
python scripts/verify_archived_results.py
```

This recomputes 26 headline values from the archived files and compares them with the values in the article.

## Smoke test

```bash
python scripts/run_analysis.py --smoke
python scripts/run_simulation.py --smoke
```

The first command trains and evaluates the proposed method only. The second repeats four simulation cases and compares them with the archive.

## Full analysis

```bash
python scripts/run_analysis.py --output outputs
python scripts/run_simulation.py --output outputs/results
```

The run times are given in [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

## Use of the method

From the command line:

```bash
python scripts/predict.py --irradiance 700 --air-temp 32 --humidity 60 --hour 12
```

In Python:

```python
from hybrid_pv import HybridPVModel, load_dataset

data = load_dataset()                       # 201 observations
train, test = data[data.day != "Day 6"], data[data.day == "Day 6"]

model = HybridPVModel().fit(train)
power = model.predict(test)                 # predicted power (W)
parts = model.decompose(test)               # physics, Fourier series, LightGBM (W)
```

To apply the method to another panel, provide a data frame with the columns listed in [`docs/DATA_DICTIONARY.md`](docs/DATA_DICTIONARY.md) and set the panel area, efficiency, and temperature coefficient at the top of `hybrid_pv/model.py`.

## Data interpretation

- The response is measured voltage multiplied by measured current of the cooled panel. It is never imputed or altered.
- The main results use 201 of 216 observations. The consistency check was developed after the prediction errors were known and uses the cooled-panel current, so the results with 216 observations should be considered together with the main results.
- Three reference-panel voltages that exceeded the open-circuit voltage were replaced by interpolation in time. They are used only in the comparison of the two panels.
- The spraying schedule differed between days, and each schedule was used on one day only. The data therefore do not support a comparison of the schedules.
- The cause of the current loss in the cooled panel has not been established. Pump power and water use are not taken into account.
- The measurements cover six days at one location and should not be generalized to other seasons or climates.

## Authors

- Dadan Hamdani (corresponding author, dadanhamdani@fmipa.unmul.ac.id) — Department of Physics, Universitas Mulawarman
- Rahmawati Munir — Department of Physics, Universitas Mulawarman
- Andrea Tri Rian Dani — Department of Mathematics, Universitas Mulawarman
- Sahara Hamas Intifadhah — Department of Physics, Universitas Mulawarman
- Lambang Subagiyo — Department of Physics Education, Universitas Mulawarman

## Funding

This research was funded by the Ministry of Higher Education, Science, and Technology of the Republic of Indonesia through the BIMA Research Grant under Master Contract No. 080/C3/DT.05.00/PL/2025, facilitated by LP2M Universitas Mulawarman under Research Contract No. 519/UN17.L1/HK/2025.

## Citation

The manuscript citation will be added after publication. Until then, please use the metadata in [`CITATION.cff`](CITATION.cff).

## License

The code is released under the [MIT License](LICENSE). The data in `data/` and the files in `results/` and `figures/` are released under the [Creative Commons Attribution 4.0 International License](https://creativecommons.org/licenses/by/4.0/).
