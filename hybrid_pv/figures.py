"""Figures 3 to 10 of the article."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .analysis import (PERFORMANCE, WEATHER, break_even_irradiance, physical_quantities)
from .data import PREDICTORS
from .model import TEMP_COEFF
from .simulation import CONDITIONS, TRAINING_DAYS, mean_rmse
from .validation import CHRONO, LODO

BLUE, ORANGE, GREY, GREEN, PURPLE = "#0B5C99", "#D55E00", "#6B6B6B", "#2A7F62", "#8E6BBF"
STYLE = {"font.size": 9, "axes.titlesize": 10, "axes.titlelocation": "left",
         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
         "legend.fontsize": 8, "savefig.dpi": 300}
plt.rcParams.update(STYLE)


def _save(fig, folder, name):
    fig.savefig(folder / name)
    plt.close(fig)


def figure_3_data(data_all, folder):
    kept, removed = data_all[data_all.flag == ""], data_all[data_all.flag != ""]
    fig = plt.figure(figsize=(12, 4.4), layout="constrained")
    left, right = fig.subfigures(1, 2, width_ratios=[1, 1.6])
    a = left.subplots()
    a.plot(kept.irradiance, kept.power_cool, "o", ms=3.5, color=BLUE, alpha=0.6,
           label=f"Kept ({len(kept)})")
    a.plot(removed.irradiance, removed.power_cool, "X", ms=7, color=ORANGE,
           label=f"Removed ({len(removed)})")
    a.set(xlabel="Irradiance (W/m²)", ylabel="Power of cooled panel (W)",
          title="Power against irradiance", ylim=(-0.5, 19))
    a.legend(loc="upper left", ncols=2)
    axes = right.subplots(2, 3, sharex=True, sharey=True).flat
    for x, (name, g) in zip(axes, data_all.groupby("day")):
        ok, bad = g[g.flag == ""], g[g.flag != ""]
        x.plot(ok.hour, ok.power_cool, "-o", ms=2.5, lw=0.9, color=BLUE)
        x.plot(bad.hour, bad.power_cool, "X", ms=6, color=ORANGE)
        x.set_title(name)
    right.supxlabel("Hour of day", fontsize=9)
    right.supylabel("Power of cooled panel (W)", fontsize=9)
    _save(fig, folder, "figure_3_measured_data.png")


def figure_4_correlation(table, folder):
    pearson = table["pearson"].unstack().T.loc[list(WEATHER), list(PERFORMANCE)]
    partial = table["partial_irradiance_fixed"].unstack().T.loc[
        ["air_temp", "humidity", "hour"], list(PERFORMANCE)]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
    for a, m, title in zip(ax, (pearson, partial),
                           ("Pearson correlation", "Partial, irradiance held fixed")):
        image = a.imshow(m.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        a.spines[:].set_visible(False)
        a.tick_params(length=0)
        a.set_title(title)
        a.set_xticks(range(5), list(PERFORMANCE.values()))
        a.set_yticks(range(len(m)), [WEATHER[x] for x in m.index])
        plt.setp(a.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
        for i, j in np.ndindex(m.shape):
            v = round(m.values[i, j], 2) + 0.0
            a.text(j, i, f"{v:.2f}".replace("-", "−"), ha="center", va="center", fontsize=9,
                   color="white" if abs(v) > 0.6 else "black")
    fig.colorbar(image, ax=ax, shrink=0.9, ticks=[-1, -0.5, 0, 0.5, 1]).set_label("Correlation")
    _save(fig, folder, "figure_4_correlation.png")


def figure_5_panels(panels, folder):
    fig, ax = plt.subplots(2, 6, figsize=(12, 5), sharex=True, sharey="row", layout="constrained")
    for j, (name, g) in enumerate(panels.groupby("day")):
        for i, (ref, cool) in enumerate((("t_ref", "t_cool"), ("power_ref", "power_cool"))):
            ax[i, j].plot(g.hour, g[ref], "-s", ms=3, lw=0.9, color=ORANGE, label="Reference panel")
            ax[i, j].plot(g.hour, g[cool], "-o", ms=3, lw=0.9, color=BLUE, label="Cooled panel")
            ax[i, j].margins(0.06)
        ax[0, j].set_title(name)
        ax[1, j].set_xticks([9, 12, 15])
    ax[0, 0].set_ylabel("Panel temperature (°C)")
    ax[1, 0].set_ylabel("Power (W)")
    ax[1, 0].set_ylim(-0.6, None)
    fig.supxlabel("Hour of day", fontsize=9)
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=2)
    _save(fig, folder, "figure_5_panels_over_time.png")


SHOWN = ["Proposed method", "Physics only", "SVR", "SVR (MAE-tuned)", "GPR",
         "Penalized Fourier + ML ensemble", "Unpenalized Fourier + ML ensemble",
         "Time series regression", "MLP", "LightGBM (MAE-tuned)", "LightGBM", "MLR", "GAM",
         "GBR", "XGBoost", "DT"]


def figure_6_comparison(metrics, predictions, folder):
    fig, ax = plt.subplots(1, 3, figsize=(12, 4.6), layout="constrained",
                           width_ratios=[1.15, 1.15, 1])
    for x, scheme, title in zip(ax, (LODO, CHRONO),
                                ("One day left out (6 days)", "Days 1–4 to Days 5–6")):
        t = metrics.loc[scheme].loc[SHOWN].sort_values("MAE", ascending=False)
        x.hlines(range(len(t)), 0, t.MAE, color="#D0D0D0", lw=1)
        x.scatter(t.MAE, range(len(t)), s=28, zorder=3,
                  color=[ORANGE if n == "Proposed method" else BLUE for n in t.index])
        x.set_yticks(range(len(t)), t.index, fontsize=8)
        x.set(xlabel="MAE (W)", title=title, xlim=(0, t.MAE.max() * 1.08))
    q = predictions[(predictions.scheme == LODO) & (predictions.model == "Proposed method")]
    top = max(q.measured.max(), q.predicted.max()) * 1.05
    ax[2].plot([0, top], [0, top], color=GREY, lw=0.9)
    ax[2].plot(q.measured, q.predicted, "o", ms=3.5, color=ORANGE, alpha=0.65)
    ax[2].set(xlabel="Measured power (W)", ylabel="Predicted power (W)",
              title="Proposed method, unseen days", xlim=(0, top), ylim=(0, top))
    _save(fig, folder, "figure_6_model_comparison.png")


def figure_7_shapley(table, imp, folder):
    names = {"irradiance": "Irradiance", "air_temp": "Air temperature", "humidity": "Humidity",
             "hour": "Hour of day"}
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.7), layout="constrained")
    order, rng = imp.total.sort_values().index, np.random.default_rng(0)
    ax[0].barh([names[x] for x in order], imp.total[order], color=BLUE, height=0.6)
    for i, x in enumerate(order):
        ax[0].text(imp.total[x] + 0.05, i, f"{imp.total[x]:.2f}", va="center")
    ax[0].set(xlabel="Mean |SHAP| (W)", title="Which input matters",
              xlim=(0, imp.total.max() * 1.18))
    others = [x for x in order if x != "irradiance"]
    for i, x in enumerate(others):
        c = (table[x].rank() - 1) / (len(table) - 1)
        s = ax[1].scatter(table[f"shap_{x}"], i + rng.uniform(-0.25, 0.25, len(table)), c=c,
                          cmap="cividis", s=9, vmin=0, vmax=1)
    ax[1].axvline(0, color=GREY, lw=0.8)
    ax[1].set_yticks(range(len(others)), [names[x] for x in others])
    ax[1].set(xlabel="SHAP value (W)", title="Inputs other than irradiance")
    bar = fig.colorbar(s, ax=ax[1], ticks=[0, 1])
    bar.ax.set_yticklabels(["low", "high"])
    bar.set_label("Input value")
    ax[2].axhline(0, color=GREY, lw=0.8)
    ax[2].scatter(table.irradiance, table.shap_irradiance_lightgbm, s=11, color=GREEN, alpha=0.6)
    ax[2].set(xlabel="Irradiance (W/m²)", ylabel="Correction (W)",
              title="LightGBM correction due to irradiance")
    _save(fig, folder, "figure_7_shapley.png")


def figure_8_gain_and_loss(panels, estimates, folder):
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    daily = [physical_quantities(q) for _, q in panels.groupby("day")]
    for i, (name, c) in enumerate(zip(list(estimates.index)[1:4], (BLUE, ORANGE, "#4D4D4D"))):
        v, lo, hi = estimates.loc[name]
        a1.plot(i + np.linspace(-0.22, 0.22, 6), [d[name] for d in daily], "o", ms=4,
                mfc="white", mec=c)
        a1.errorbar(i, v, [[v - lo], [hi - v]], fmt="D", ms=7, color=c, capsize=4)
    a1.axhline(0, color=GREY, lw=0.8)
    a1.set_xticks(range(3), ["Expected\nfrom cooling", "Measured\ncurrent", "Measured\npower"])
    a1.set(xlim=(-0.5, 2.5), ylabel="Cooled vs reference panel (%)", title="Gain and loss")

    estimate, drop = estimates.estimate, panels.temp_drop
    loss = estimate["Median current loss (%)"] / 100
    change = 100 * (panels.power_cool / panels.power_ref - 1)
    group = pd.cut(drop, [-10, 5, 10, 15, 20, 31])
    t, shown = np.linspace(0, 30, 61), change.between(-70, 75)
    a2.axhline(0, color=GREY, lw=0.8)
    a2.plot(drop[shown], change[shown], "o", ms=3, color="#9BB7CC", label="Measurement")
    a2.plot(drop.groupby(group, observed=True).median(),
            change.groupby(group, observed=True).median(), "D", ms=7, color=BLUE,
            label="Median per class")
    a2.plot(t, 100 * ((1 - TEMP_COEFF * (20 - t)) / (1 - TEMP_COEFF * 20) * (1 - loss) - 1),
            color=ORANGE, lw=1.6, label=f"Formula, {100 * loss:.0f}% current loss")
    a2.text(31, -67, f"{(~shown).sum()} points not shown", ha="right", fontsize=8, color=GREY)
    a2.set(ylim=(-70, 150), xlim=(-6, 31.5), xlabel="Temperature drop (°C)",
           ylabel="Power change (%)", title="Power against cooling")
    a2.legend(loc="upper left")

    k_ref = estimate["Heating of the reference panel (degC per 100 W/m2)"] / 100
    k_cool = estimate["Heating of the cooled panel (degC per 100 W/m2)"] / 100
    point = estimate["Break-even irradiance (W/m2)"]
    x = np.linspace(0, 12, 49)
    a3.plot(x, [break_even_irradiance(v / 100, k_ref, k_cool) for v in x], color=BLUE, lw=1.8)
    a3.axvspan(*estimates.loc["Median current loss (%)", ["lower_95", "upper_95"]],
               color=ORANGE, alpha=0.13, lw=0)
    a3.plot(100 * loss, point, "D", ms=8, color=ORANGE)
    a3.text(3.6, 800, "Spraying gains", ha="center")
    a3.text(6.6, 150, "Spraying loses", ha="center")
    a3.annotate("This study\n(calculated)", (100 * loss, point), xytext=(-10, 8),
                textcoords="offset points", ha="right", color="#A84900")
    a3.set(xlim=(0, 12.2), ylim=(0, 1100), xlabel="Current loss (%)",
           ylabel="Break-even irradiance (W/m²)", title="Break-even point")
    _save(fig, folder, "figure_8_gain_and_loss.png")


def figure_9_simulation(sim, folder):
    lines = {"Proposed method": ("Proposed", ORANGE, "o", "-", 2.2),
             "Physics only": ("Physics only", GREY, "s", "--", 1.2),
             "Fourier + LightGBM (no physics)":
                 ("Fourier + LightGBM, no physics", GREEN, "^", "-.", 1.2),
             "LightGBM": ("LightGBM", BLUE, "D", ":", 1.4),
             "SVR": ("SVR", PURPLE, "v", "-", 1.2)}
    m = mean_rmse(sim)
    fig, ax = plt.subplots(2, 3, figsize=(12, 6.4), layout="constrained", sharex=True)
    for x, c in zip(ax.flat, range(1, 7)):
        for name, (label, color, marker, ls, lw) in lines.items():
            x.plot(m.loc[c].index, m.loc[c][name], color=color, marker=marker, ls=ls, lw=lw,
                   ms=4.5, label=label)
        x.set_xscale("log")
        x.set_xticks(TRAINING_DAYS, TRAINING_DAYS)
        x.minorticks_off()
        x.set_ylim(0, None)
        x.set_title(CONDITIONS[c])
    for x in ax[:, 0]:
        x.set_ylabel("RMSE against true power (W)")
    for x in ax[1]:
        x.set_xlabel("Training days")
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=5)
    _save(fig, folder, "figure_9_simulation.png")


def artificial_days(data) -> dict:
    """Weather of a clear, a partly cloudy, and an overcast day, 09:00 to 16:00."""
    t = np.arange(9, 16.01, 0.25)
    sky, warmth = np.sin(np.pi * (t - 6) / 12), np.sin(np.pi * (t - 8) / 12)
    passing = np.where(np.floor((t - 9) * 4 / 3).astype(int) % 2 == 0, 0.9, 0.35)
    days = {"Clear": (1000 * sky, 31 + 5 * warmth),
            "Partly cloudy": (1000 * sky * passing, 30 + 4 * warmth),
            "Overcast": (220 * sky, 28 + 2.5 * warmth)}
    out = {}
    for name, (G, Ta) in days.items():
        RH = np.clip(data.humidity.median() - 1.5 * (Ta - data.air_temp.median()),
                     data.humidity.min(), data.humidity.max())
        out[name] = pd.DataFrame(dict(zip(PREDICTORS, (G, Ta, RH, t))))
    return out


def figure_10_prediction(forecasts, folder):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained", sharey=True)
    for x, (name, r) in zip(ax, forecasts.items()):
        x.fill_between(r.hour, r.lower_90, r.upper_90, color=BLUE, alpha=0.18, lw=0,
                       label="90% range")
        x.plot(r.hour, r.predicted, color=BLUE, lw=1.8, label="Prediction")
        x.set(title=name, xlabel="Hour of day")
    ax[0].set_ylabel("Predicted power (W)")
    ax[0].legend(loc="upper left")
    ax[0].set_ylim(0, 21)
    _save(fig, folder, "figure_10_artificial_days.png")
