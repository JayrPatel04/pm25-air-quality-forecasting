"""Static figures for the README and docs (matplotlib, light theme, validated categorical slots)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from statsmodels.tsa.seasonal import STL  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ_LIGHT = "#9dc8f7"

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "savefig.dpi": 130,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2,
        "axes.titlecolor": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "legend.frameon": False,
        "lines.linewidth": 2,
    }
)


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def _hbar(ax, labels, values, fmt):
    y = np.arange(len(labels))
    ax.barh(y, values, color=BLUE, height=0.6)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    for yi, v in zip(y, values, strict=True):
        ax.text(v, yi, " " + fmt(v), va="center", color=INK, fontsize=9)
    ax.set_xlim(0, max(values) * 1.22)


def fig_data_volume(metrics: dict, source_summary: pd.DataFrame, out: Path) -> list[Path]:
    etl = metrics["etl"]
    paths = []
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    by_fmt = source_summary.groupby("format")["raw_records"].sum().sort_values(ascending=False)
    n_src = source_summary.groupby("format").size()
    labels = [f"{f} ({n_src[f]} sources)" for f in by_fmt.index]
    _hbar(axes[0], labels, by_fmt.values / 1e6, lambda v: f"{v:.2f}M")
    axes[0].set_title(
        f"Raw records by source format ({etl['raw_records'] / 1e6:.1f}M total, {etl['n_sources']} sources)"
    )
    axes[0].set_xlabel("records (millions)")
    sizes = [etl["raw_bytes"], etl["native_parquet_bytes"], etl["processed_bytes"]]
    names = [
        "Raw files (CSV / JSON)",
        "Cleaned, native resolution\n(Parquet, lossless)",
        "Curated hourly store\n(Parquet + GeoParquet)",
    ]
    _hbar(axes[1], names, [s / 2**20 for s in sizes], lambda v: f"{v:.1f} MB")
    axes[1].set_title(f"Storage: {etl['dataset_size_reduction_pct']:.1f}% smaller end to end")
    axes[1].set_xlabel("size (MB)")
    fig.tight_layout()
    paths.append(_save(fig, out / "data_volume.png"))

    f = etl["funnel"]
    steps = [
        ("Raw records parsed", f["raw_records"]),
        ("Valid after sentinel / bounds / dedup", f["native_valid_records"]),
        (
            "Hourly means (coverage >= 50%)",
            f["hourly_records"] + f.get("flatline", 0) + f.get("hampel_spike", 0),
        ),
        ("Hourly after spike + stuck-sensor QC", f["hourly_records"]),
    ]
    fig, ax = plt.subplots(figsize=(8, 2.8))
    _hbar(ax, [s[0] for s in steps], [s[1] / 1e6 for s in steps], lambda v: f"{v:.2f}M")
    ax.set_title("Cleaning funnel")
    ax.set_xlabel("records (millions)")
    paths.append(_save(fig, out / "cleaning_funnel.png"))
    return paths


def fig_station_map(stations, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6.2, 6.6))
    for kind, color, label, marker in (
        ("aq", BLUE, "Air-quality station", "o"),
        ("met", ORANGE, "Meteorology source", "^"),
    ):
        s = stations[stations["kind"] == kind]
        ax.scatter(
            s.geometry.x,
            s.geometry.y,
            s=36,
            c=color,
            marker=marker,
            edgecolors="white",
            linewidths=1.2,
            label=f"{label} ({len(s)})",
            zorder=3,
        )
    aq = stations[(stations["kind"] == "aq") & stations["met_station_id"].notna()]
    lookup = stations.set_index("station_id").geometry
    for _, r in aq.iterrows():
        m = lookup.get(r["met_station_id"])
        if m is not None:
            ax.plot([r.geometry.x, m.x], [r.geometry.y, m.y], color=AXIS, lw=0.8, zorder=1)
    ax.set_title("Stations, grid cells and nearest-meteorology pairing")
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    ax.set_aspect("equal")
    ax.legend(loc="upper right")
    return _save(fig, out / "station_map.png")


def fig_temporal(panel: pd.DataFrame, temporal: dict, out: Path) -> list[Path]:
    paths = []
    sid = temporal["stations_analysed"][0]
    s = panel[panel["station_id"] == sid].set_index("ts_utc")["pm25"].interpolate(limit=6).dropna()
    start = max(0, min(24 * 300, len(s) - 24 * 28))  # a late-autumn window when the data allows it
    win = np.log1p(s.iloc[start : start + 24 * 28])
    res = STL(win.to_numpy(), period=24, robust=True).fit()
    fig, axes = plt.subplots(4, 1, figsize=(10, 6.4), sharex=True)
    for ax, series, name in zip(
        axes,
        (win.to_numpy(), res.trend, res.seasonal, res.resid),
        ("log(1 + PM2.5)", "trend", "24 h seasonal", "residual"),
        strict=True,
    ):
        ax.plot(win.index, series, color=BLUE, lw=1.2)
        ax.set_ylabel(name, fontsize=9)
    axes[0].set_title(f"STL decomposition, 4 weeks at {sid}")
    fig.tight_layout()
    paths.append(_save(fig, out / "stl_decomposition.png"))

    pg = temporal["periodogram_reference"]
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.loglog(pg["periods_h"], pg["power"], color=BLUE, lw=1.5)
    for p in (24, 12, 168):
        ax.axvline(p, color=AXIS, lw=1, ls="--")
        ax.text(p, ax.get_ylim()[1], f" {p} h", color=INK2, fontsize=8, va="top")
    ax.set_xlabel("period (hours)")
    ax.set_ylabel("power")
    ax.set_title("Welch periodogram of hourly PM2.5")
    paths.append(_save(fig, out / "periodogram.png"))

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.2), sharey=True)
    lags = np.arange(len(temporal["ccf"]["rh"]))
    for ax, v, color, title in (
        (axes[0], "rh", BLUE, "relative humidity"),
        (axes[1], "ws", BLUE, "wind speed"),
    ):
        c = np.array(temporal["ccf"][v])
        ax.axhspan(-temporal["ccf_ci95"], temporal["ccf_ci95"], color=GRID)
        ax.plot(lags, c, color=color)
        k = temporal["ccf_peaks"][v]["peak_lag_h"]
        ax.scatter([k], [c[k]], s=50, color=color, edgecolors="white", zorder=3)
        ax.annotate(
            f"peak at {k} h", (k, c[k]), textcoords="offset points", xytext=(8, -12), color=INK, fontsize=9
        )
        ax.axhline(0, color=AXIS, lw=1)
        ax.set_title(f"corr(PM2.5 at t, {title} at t - k)")
        ax.set_xlabel("lag k (hours)")
    axes[0].set_ylabel("cross-correlation (anomalies)")
    fig.tight_layout()
    paths.append(_save(fig, out / "lagged_cross_correlation.png"))

    local = panel["ts_utc"].dt.tz_convert("Asia/Kolkata")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.2))
    diurnal = panel.groupby(local.dt.hour)["pm25"].median()
    axes[0].plot(diurnal.index, diurnal.values, color=BLUE, marker="o", ms=4)
    axes[0].set_title("Median PM2.5 by hour of day (IST)")
    axes[0].set_xlabel("hour")
    axes[0].set_ylabel("PM2.5 (ug/m3)")
    monthly = panel.groupby(local.dt.month)["pm25"].median()
    axes[1].bar(monthly.index, monthly.values, color=BLUE, width=0.6)
    axes[1].set_xticks(range(1, 13), list("JFMAMJJASOND"))
    axes[1].set_title("Median PM2.5 by month")
    axes[1].grid(axis="x", visible=False)
    fig.tight_layout()
    paths.append(_save(fig, out / "seasonality.png"))
    return paths


def fig_models(reg: dict, preds: pd.DataFrame, coef: pd.DataFrame, out: Path) -> list[Path]:
    paths = []
    fig, ax = plt.subplots(figsize=(8, 3.2))
    names = [
        "Baseline\n(same-hour RH, wind, temp)",
        "Lagged meteorology\n(+ 1-24 h lags, rolling, calm share)",
    ]
    hold = [reg["baseline"]["holdout"]["r2"], reg["lagged"]["holdout"]["r2"]]
    cv = [reg["baseline"]["cv"]["r2_mean"], reg["lagged"]["cv"]["r2_mean"]]
    cv_sd = [reg["baseline"]["cv"]["r2_std"], reg["lagged"]["cv"]["r2_std"]]
    x = np.arange(2)
    ax.bar(
        x - 0.19,
        cv,
        0.34,
        yerr=cv_sd,
        color=SEQ_LIGHT,
        label="rolling-origin CV (mean +/- sd)",
        error_kw={"ecolor": INK2, "lw": 1},
    )
    ax.bar(x + 0.19, hold, 0.34, color=BLUE, label="chronological hold-out")
    for xi, v in zip(x + 0.19, hold, strict=True):
        ax.text(xi, v + 0.02, f"{v:.3f}", ha="center", color=INK, fontsize=10, fontweight="bold")
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1)
    ax.set_ylabel("R2 (ug/m3 scale)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    ax.set_title("Out-of-sample R2: lagged humidity and wind features")
    paths.append(_save(fig, out / "model_comparison.png"))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharex=True, sharey=True)
    lim = float(np.quantile(preds["pm25"], 0.995))
    for ax, col, title in (
        (axes[0], "pred_baseline", "Baseline"),
        (axes[1], "pred_lagged", "Lagged meteorology"),
    ):
        hb = ax.hexbin(
            preds["pm25"],
            preds[col],
            gridsize=60,
            extent=(0, lim, 0, lim),
            mincnt=1,
            bins="log",
            cmap="Blues",
        )
        ax.plot([0, lim], [0, lim], color=ORANGE, lw=1.5)
        r2 = reg["baseline" if col == "pred_baseline" else "lagged"]["holdout"]["r2"]
        ax.set_title(f"{title}: R2 = {r2:.3f}")
        ax.set_xlabel("observed PM2.5 (ug/m3)")
    axes[0].set_ylabel("predicted PM2.5 (ug/m3)")
    fig.colorbar(hb, ax=axes, label="station-hours (log)", shrink=0.8)
    paths.append(_save(fig, out / "predicted_vs_observed.png"))

    rc = reg["residual_ccf"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.2), sharey=True)
    for ax, v, title in ((axes[0], "rh", "relative humidity"), (axes[1], "ws", "wind speed")):
        for name, color in (("baseline", ORANGE), ("lagged", BLUE)):
            c = rc[name][v]
            ax.plot(range(len(c)), c, color=color, label=f"{name} model residuals")
        ax.axhline(0, color=AXIS, lw=1)
        ax.set_title(f"corr(residual at t, {title} at t - k)")
        ax.set_xlabel("lag k (hours)")
    axes[0].set_ylabel("cross-correlation")
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    paths.append(_save(fig, out / "residual_diagnostics.png"))

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.2))
    for ax, v, title in ((axes[0], "rh", "Relative humidity lags"), (axes[1], "ws", "Wind speed lags")):
        rows = coef[coef.index.str.match(rf"^{v}(_lag\d+)?$")]
        k = [0 if r == v else int(r.split("lag")[1]) for r in rows.index]
        order = np.argsort(k)
        k, rows = np.array(k)[order], rows.iloc[order]
        ax.errorbar(
            k,
            rows["coef"],
            yerr=[rows["coef"] - rows["ci_low"], rows["ci_high"] - rows["coef"]],
            color=BLUE,
            marker="o",
            ms=5,
            capsize=3,
            lw=1.5,
        )
        ax.axhline(0, color=AXIS, lw=1)
        ax.set_title(f"{title}: distributed-lag coefficients (95% CI)")
        ax.set_xlabel("lag (hours)")
    axes[0].set_ylabel("effect on log(1 + PM2.5) per unit")
    fig.tight_layout()
    paths.append(_save(fig, out / "lag_coefficients.png"))
    return paths


def fig_forecast(bt: pd.DataFrame, fc: dict, panel: pd.DataFrame, out: Path) -> list[Path]:
    paths = []
    sid = fc["stations"][0]
    b = bt[bt["station_id"] == sid]
    fig, ax = plt.subplots(figsize=(10, 3.4))
    daily = panel[panel["station_id"] == sid].set_index("ts_utc")["pm25"].resample("D").mean()
    actual = daily[
        (daily.index >= b["date"].min() - pd.Timedelta(days=10)) & (daily.index <= b["date"].max())
    ]
    ax.plot(actual.index, actual.values, color=INK2, lw=1.5, label="observed daily mean")
    for i, (_, g) in enumerate(b.groupby("origin")):
        ax.fill_between(
            g["date"],
            g["lo80"],
            g["hi80"],
            color=SEQ_LIGHT,
            alpha=0.5,
            lw=0,
            label="80% interval" if i == 0 else None,
        )
        ax.plot(g["date"], g["sarimax"], color=BLUE, label="SARIMAX 7-day forecast" if i == 0 else None)
    ax.set_ylabel("PM2.5 (ug/m3)")
    ax.set_title(f"Rolling-origin backtest at {sid}")
    ax.legend(loc="upper left", ncols=3)
    paths.append(_save(fig, out / "forecast_backtest.png"))

    hs = sorted(int(h) for h in fc["by_horizon"])
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    for m, color, label in (
        ("sarimax", BLUE, "SARIMAX + lagged met"),
        ("persistence", ORANGE, "persistence"),
        ("seasonal_naive", AQUA, "seasonal naive (7 d)"),
    ):
        ax.plot(
            hs, [fc["by_horizon"][str(h)][m]["mae"] for h in hs], color=color, marker="o", ms=5, label=label
        )
    ax.set_xlabel("forecast horizon (days)")
    ax.set_ylabel("MAE (ug/m3)")
    ax.set_title("Forecast error by horizon")
    ax.legend(loc="upper left")
    paths.append(_save(fig, out / "forecast_by_horizon.png"))
    return paths


def load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text())
