"""Interactive dashboard over the pipeline outputs.

    streamlit run app/streamlit_app.py

Reads data/processed, data/features and reports/ only. Run the pipeline (`make demo` or `pm25 run-all`)
first.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pm25.config import load_config  # noqa: E402
from pm25.etl.storage import read_stations  # noqa: E402

BLUE, ORANGE, AQUA, INK2, GRID = "#257de0", "#f47230", "#00b894", "#666666", "#e7e7e7"
st.set_page_config(page_title="PM2.5 Analysis & Forecasting", page_icon="🌫️", layout="wide")
cfg = load_config(ROOT / "configs/pipeline.yaml", root=ROOT)


@st.cache_data
def load():
    p = cfg.paths
    metrics = json.loads((p.reports / "metrics.json").read_text())
    tables = p.reports / "tables"
    out = {
        "metrics": metrics,
        "panel": pd.read_parquet(p.features / "panel.parquet"),
        "stations": pd.DataFrame(read_stations(p.processed).drop(columns="geometry")),
        "sources": pd.read_csv(tables / "source_summary.csv"),
        "temporal": json.loads((tables / "temporal_analysis.json").read_text()),
        "reg": json.loads((tables / "regression_results.json").read_text()),
        "fc": json.loads((tables / "forecast_results.json").read_text()),
        "preds": pd.read_parquet(p.features / "holdout_predictions.parquet"),
        "bt": pd.read_parquet(p.features / "forecast_backtest.parquet"),
        "coef": pd.read_csv(tables / "lagged_model_met_coefficients.csv", index_col=0),
        "per_station": pd.read_csv(tables / "per_station_r2.csv"),
    }
    return out


def style(fig, h=340):
    fig.update_layout(
        height=h,
        margin=dict(l=10, r=10, t=78, b=10),
        plot_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0),
        font=dict(size=12),
    )
    fig.update_xaxes(gridcolor=GRID, linecolor="#c2c2c2")
    fig.update_yaxes(gridcolor=GRID, linecolor="#c2c2c2")
    return fig


try:
    D = load()
except FileNotFoundError as exc:
    st.error(f"Pipeline outputs not found ({exc.filename}). Run `make demo` or `pm25 run-all` first.")
    st.stop()

m = D["metrics"]
e, r, f = m["etl"], m["regression"], m["forecast"]
d0 = pd.Timestamp(e["date_start"]).tz_convert("Asia/Kolkata").ceil("D").strftime("%b %Y")
d1 = pd.Timestamp(e["date_end"]).tz_convert("Asia/Kolkata").strftime("%b %Y")
st.markdown(
    """
<style>
.block-container {padding-top: 2.2rem; max-width: 1400px;}
.hero h1 {font-size: 2.1rem; margin: 0 0 .2rem 0; letter-spacing: -.01em;}
.hero p {color: #555; margin: 0 0 1.2rem 0; font-size: 1rem;}
.kpis {display: grid; grid-template-columns: repeat(5, 1fr); gap: 14px; margin-bottom: 1.4rem;}
.kpi {border: 1px solid #e6e9ef; border-radius: 12px; padding: 14px 16px; background: #fbfcfe;}
.kpi .label {font-size: .78rem; color: #666; text-transform: uppercase; letter-spacing: .04em;}
.kpi .value {font-size: 1.75rem; font-weight: 700; color: #191919; margin-top: 2px;}
.kpi .sub {font-size: .82rem; color: #257de0; margin-top: 2px;}
.stTabs [role="tab"] p {font-size: .95rem; font-weight: 600;}
</style>
""",
    unsafe_allow_html=True,
)
cards = [
    (
        "Raw records",
        f"{e['raw_records'] / 1e6:.1f}M",
        f"from {e['n_sources']} sources in {e['n_formats']} formats",
    ),
    (
        "Curated dataset",
        f"{e['processed_bytes'] / 2**20:.0f} MB",
        f"{e['dataset_size_reduction_pct']:.1f}% smaller than raw",
    ),
    ("Monitoring stations", f"{e['n_stations']}", f"{e['n_grid_cells']} grid cells, {d0} to {d1}"),
    (
        "PM2.5 R2 (hold-out)",
        f"{r['lagged_r2_holdout']:.3f}",
        f"up from {r['baseline_r2_holdout']:.3f} with lagged met",
    ),
    ("7-day forecast skill", f"{f['skill_vs_persistence']:.0%}", "lower RMSE than persistence"),
]
st.markdown(
    '<div class="hero"><h1>PM2.5 Air Quality Analysis &amp; Forecasting</h1>'
    "<p>Multi-source ingestion, ETL, temporal analysis and forecasting for Indian monitoring networks</p></div>"
    + '<div class="kpis">'
    + "".join(
        f'<div class="kpi"><div class="label">{a}</div><div class="value">{b}</div><div class="sub">{c}</div></div>'
        for a, b, c in cards
    )
    + "</div>",
    unsafe_allow_html=True,
)

tabs = st.tabs(["Map", "Station explorer", "Temporal analysis", "Regression", "Forecast", "Data pipeline"])

# ------------------------------------------------------------------------------------------------ Map
with tabs[0]:
    panel = D["panel"]
    stats = panel.groupby("station_id")["pm25"].agg(mean_pm25="mean", coverage=lambda s: s.notna().mean())
    s = D["stations"].merge(stats, on="station_id", how="left")
    s["kind_label"] = s["kind"].map({"aq": "Air-quality station", "met": "Meteorology source"})
    s["size"] = np.where(s["kind"] == "aq", 12, 8)
    fig = px.scatter_map(
        s,
        lat="lat",
        lon="lon",
        color="kind_label",
        size="size",
        size_max=12,
        zoom=3.9,
        center={"lat": 22.0, "lon": 80.0},
        hover_name="name",
        color_discrete_sequence=[BLUE, ORANGE],
        hover_data={
            "station_id": True,
            "grid_cell": True,
            "mean_pm25": ":.1f",
            "met_distance_km": ":.1f",
            "size": False,
            "lat": ":.3f",
            "lon": ":.3f",
        },
        map_style="carto-positron",
        height=560,
    )
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), legend=dict(title=None, y=0.99, x=0.01))
    st.plotly_chart(fig, width="stretch")
    st.dataframe(
        s[s["kind"] == "aq"][
            ["station_id", "name", "grid_cell", "met_station_id", "met_distance_km", "mean_pm25", "coverage"]
        ].round(2),
        width="stretch",
        hide_index=True,
    )

# ----------------------------------------------------------------------------------- Station explorer
with tabs[1]:
    stations = sorted(panel["station_id"].unique())
    a, b = st.columns([2, 1])
    sid = a.selectbox("Station", stations)
    sub = panel[panel["station_id"] == sid].set_index("ts_utc").sort_index()
    rng = b.date_input("Window", (sub.index.max().date() - pd.Timedelta(days=30), sub.index.max().date()))
    if isinstance(rng, tuple) and len(rng) == 2:
        sub = sub.loc[str(rng[0]) : str(rng[1])]
    for col, name, unit in (
        ("pm25", "PM2.5", "ug/m3"),
        ("rh", "Relative humidity", "%"),
        ("ws", "Wind speed", "m/s"),
    ):
        fig = go.Figure(
            go.Scatter(x=sub.index, y=sub[col], mode="lines", line=dict(color=BLUE, width=1.6), name=name)
        )
        fig.update_layout(title=f"{name} ({unit})", hovermode="x unified")
        st.plotly_chart(style(fig, 240), width="stretch")
    st.caption(f"Meteorology source: {sub['met_source'].value_counts(normalize=True).round(3).to_dict()}")

# ---------------------------------------------------------------------------------- Temporal analysis
with tabs[2]:
    t = D["temporal"]
    cc = st.columns(2)
    for col, v, title in ((cc[0], "rh", "relative humidity"), (cc[1], "ws", "wind speed")):
        y = t["ccf"][v]
        fig = go.Figure()
        fig.add_hrect(y0=-t["ccf_ci95"], y1=t["ccf_ci95"], fillcolor=GRID, line_width=0)
        fig.add_trace(go.Scatter(x=list(range(len(y))), y=y, line=dict(color=BLUE), name="CCF"))
        fig.update_layout(title=f"corr(PM2.5 at t, {title} at t-k)", xaxis_title="lag k (hours)")
        col.plotly_chart(style(fig), width="stretch")
    local = panel["ts_utc"].dt.tz_convert("Asia/Kolkata")
    cc = st.columns(2)
    d = panel.groupby(local.dt.hour)["pm25"].median()
    cc[0].plotly_chart(
        style(
            px.line(
                x=d.index,
                y=d.values,
                markers=True,
                labels={"x": "hour (IST)", "y": "median PM2.5"},
                title="Diurnal profile",
                color_discrete_sequence=[BLUE],
            )
        ),
        width="stretch",
    )
    mo = panel.groupby(local.dt.month)["pm25"].median()
    cc[1].plotly_chart(
        style(
            px.bar(
                x=mo.index,
                y=mo.values,
                labels={"x": "month", "y": "median PM2.5"},
                title="Seasonal profile",
                color_discrete_sequence=[BLUE],
            )
        ),
        width="stretch",
    )
    st.subheader("Per-station diagnostics")
    rows = [
        {
            "station": k,
            **{kk: vv for kk, vv in v.items() if kk != "top_periods_h"},
            "top periods (h)": ", ".join(map(str, v["top_periods_h"][:3])),
        }
        for k, v in t["per_station"].items()
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

# ----------------------------------------------------------------------------------------- Regression
with tabs[3]:
    reg = D["reg"]
    tbl = pd.DataFrame(
        {
            name: {
                "hold-out R2": reg[k]["holdout"]["r2"],
                "RMSE": reg[k]["holdout"]["rmse"],
                "MAE": reg[k]["holdout"]["mae"],
                "CV R2": f"{reg[k]['cv']['r2_mean']} +/- {reg[k]['cv']['r2_std']}",
            }
            for name, k in (("Baseline", "baseline"), ("Lagged meteorology", "lagged"))
        }
    ).T
    st.dataframe(tbl, width="stretch")
    st.caption(
        f"Nested F-test for the lag block: F = {reg['nested_f_test']['f']}, p {'< 1e-300' if reg['nested_f_test']['p_value'] == 0 else '= ' + format(reg['nested_f_test']['p_value'], '.2e')}, "
        f"{reg['nested_f_test']['df_diff']} extra terms. Hold-out: {reg['test_start'][:10]} to {reg['test_end'][:10]}."
    )
    cc = st.columns(2)
    for col, v, title in ((cc[0], "rh", "humidity"), (cc[1], "ws", "wind")):
        fig = go.Figure()
        for name, color in (("baseline", ORANGE), ("lagged", BLUE)):
            y = reg["residual_ccf"][name][v]
            fig.add_trace(
                go.Scatter(x=list(range(len(y))), y=y, name=f"{name} residuals", line=dict(color=color))
            )
        fig.update_layout(title=f"Residual correlation with past {title}", xaxis_title="lag (hours)")
        col.plotly_chart(style(fig), width="stretch")
    preds = D["preds"]
    sid2 = st.selectbox("Hold-out predictions for station", sorted(preds["station_id"].unique()))
    p = preds[preds["station_id"] == sid2].sort_values("ts_utc").tail(24 * 21)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=p["ts_utc"], y=p["pm25"], name="observed", line=dict(color=INK2, width=1.4)))
    fig.add_trace(
        go.Scatter(x=p["ts_utc"], y=p["pred_baseline"], name="baseline", line=dict(color=ORANGE, width=1.4))
    )
    fig.add_trace(
        go.Scatter(x=p["ts_utc"], y=p["pred_lagged"], name="lagged", line=dict(color=BLUE, width=1.8))
    )
    fig.update_layout(
        title="Last 3 weeks of the hold-out", hovermode="x unified", yaxis_title="PM2.5 (ug/m3)"
    )
    st.plotly_chart(style(fig, 380), width="stretch")
    ps = D["per_station"].sort_values("r2_lagged")
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=ps["r2_baseline"],
            y=ps["station_id"],
            mode="markers",
            name="baseline",
            marker=dict(color=ORANGE, size=8),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ps["r2_lagged"],
            y=ps["station_id"],
            mode="markers",
            name="lagged",
            marker=dict(color=BLUE, size=8),
        )
    )
    fig.update_layout(title="Hold-out R2 per station", xaxis_title="R2")
    st.plotly_chart(style(fig, min(760, max(360, 14 * len(ps)))), width="stretch")

# ------------------------------------------------------------------------------------------- Forecast
with tabs[4]:
    fc, bt = D["fc"], D["bt"]
    sid3 = st.selectbox("Station", fc["stations"])
    b = bt[bt["station_id"] == sid3]
    daily = panel[panel["station_id"] == sid3].set_index("ts_utc")["pm25"].resample("D").mean()
    daily = daily[daily.index >= b["date"].min() - pd.Timedelta(days=10)]
    fig = go.Figure(go.Scatter(x=daily.index, y=daily.values, name="observed", line=dict(color=INK2)))
    for i, (_, g) in enumerate(b.groupby("origin")):
        fig.add_trace(
            go.Scatter(
                x=list(g["date"]) + list(g["date"][::-1]),
                y=list(g["hi80"]) + list(g["lo80"][::-1]),
                fill="toself",
                mode="lines",
                fillcolor="rgba(37,125,224,0.18)",
                line=dict(width=0),
                name="80% interval",
                showlegend=i == 0,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=g["date"],
                y=g["sarimax"],
                mode="lines",
                line=dict(color=BLUE),
                name="SARIMAX",
                showlegend=i == 0,
            )
        )
    fig.update_layout(title="Rolling-origin 7-day forecasts", yaxis_title="PM2.5 (ug/m3)")
    st.plotly_chart(style(fig, 420), width="stretch")
    hs = sorted(fc["by_horizon"], key=int)
    fig = go.Figure()
    for mname, color in (("sarimax", BLUE), ("persistence", ORANGE), ("seasonal_naive", AQUA)):
        fig.add_trace(
            go.Scatter(
                x=[int(h) for h in hs],
                y=[fc["by_horizon"][h][mname]["mae"] for h in hs],
                name={
                    "sarimax": "SARIMAX + lagged met",
                    "persistence": "Persistence",
                    "seasonal_naive": "Seasonal naive (7 d)",
                }[mname],
                mode="lines+markers",
                line=dict(color=color),
            )
        )
    fig.update_layout(title="MAE by horizon (days)", yaxis_title="MAE (ug/m3)")
    st.plotly_chart(style(fig), width="stretch")
    st.caption(fc["setup"])

# -------------------------------------------------------------------------------------- Data pipeline
with tabs[5]:
    funnel = e["funnel"]
    steps = ["raw_records", "native_valid_records", "hourly_records"]
    fig = go.Figure(
        go.Funnel(
            y=["Raw records", "Valid native records", "Curated hourly records"],
            x=[funnel[k] for k in steps],
            marker=dict(color=BLUE),
        )
    )
    st.plotly_chart(style(fig, 300), width="stretch")
    labels = {
        "missing": "Missing values",
        "non_numeric": "Text markers (NA, None, -)",
        "duplicate": "Duplicate uploads",
        "sentinel": "Logger sentinels (-999, 9999)",
        "hampel_spike": "Spikes (Hampel filter)",
        "out_of_bounds": "Outside physical range",
        "flatline": "Stuck sensor runs",
        "low_hourly_coverage": "Hours below coverage rule",
        "unknown_parameter": "Unrecognised parameters",
        "unit_mismatch": "Unit family mismatch",
        "bad_timestamp": "Unparseable timestamps",
        "unit_assumed_canonical": "Unit taken from source config",
    }
    rules = pd.DataFrame(
        [
            {"Quality rule": labels.get(k, k), "Records handled": v}
            for k, v in funnel.items()
            if k not in steps
        ]
    ).sort_values("Records handled", ascending=False)
    st.subheader("Quality rules")
    st.dataframe(rules, width="stretch", hide_index=True)
    st.subheader("Sources")
    st.dataframe(D["sources"], width="stretch", hide_index=True)
