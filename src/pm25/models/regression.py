"""Baseline vs lagged-meteorology regression (Statsmodels OLS), evaluated out of sample.

The experiment is an ablation: both models share target, rows, calendar terms and station fixed
effects. The only difference is the lagged humidity / wind block. Reported:

* rolling-origin CV R2 (mean +/- sd) and final chronological hold-out R2, RMSE, MAE on the
  original ug/m3 scale (log1p model back-transformed with Duan's smearing estimator)
* nested-model F-test and AIC/BIC on the training block (are the lag terms jointly significant?)
* HC1-robust coefficients with confidence intervals for the meteorological terms
* optional gradient-boosting reference on the same lagged features (is linear leaving much behind?)

Station fixed effects use the *within* estimator: y and X are demeaned per station on the training
data, OLS runs on the demeaned arrays, and station intercepts are recovered for prediction. This is
numerically identical to adding one dummy per station but needs 35 columns instead of 85, which keeps
memory flat as the station count grows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tsa.stattools import ccf

from pm25.config import Config
from pm25.features.build import model_frame
from pm25.models.evaluation import holdout_split, regression_metrics, rolling_origin_splits
from pm25.utils.io import get_logger, update_metrics, write_json

log = get_logger("pm25.models")


class FixedEffectsLogOLS:
    """OLS with station fixed effects on log1p(y); predictions back-transformed with smearing."""

    def __init__(self, transform: str = "log1p"):
        self.transform = transform
        self.res = None
        self.alpha: pd.Series | None = None
        self.smear = 1.0
        self.n_groups = 0

    def _fwd(self, y):
        return np.log1p(y) if self.transform == "log1p" else np.asarray(y, dtype="float64")

    def fit(
        self, X: pd.DataFrame, y: np.ndarray, groups: pd.Series, robust: bool = True
    ) -> FixedEffectsLogOLS:
        X = X.astype("float64")
        z = pd.Series(self._fwd(y), index=X.index)
        g = groups.to_numpy()
        xbar = X.groupby(g).transform("mean")
        zbar = z.groupby(g).transform("mean")
        self.res = sm.OLS(z - zbar, X - xbar).fit(cov_type="HC1" if robust else "nonrobust")
        beta = self.res.params
        self.alpha = (z - X @ beta).groupby(g).mean()
        self.n_groups = len(self.alpha)
        if self.transform == "log1p":
            self.smear = float(np.mean(np.exp(self.res.resid)))
        return self

    def predict(self, X: pd.DataFrame, groups: pd.Series) -> np.ndarray:
        a = groups.map(self.alpha).fillna(self.alpha.mean()).to_numpy()
        z = a + X.astype("float64").to_numpy() @ self.res.params.to_numpy()
        if self.transform == "log1p":
            return np.maximum(np.exp(z) * self.smear - 1, 0)
        return z

    @property
    def df_resid(self) -> float:
        return float(self.res.df_resid - self.n_groups)  # demeaning uses one dof per station


def nested_f_test(restricted: FixedEffectsLogOLS, full: FixedEffectsLogOLS) -> dict:
    """Classical F-test that the extra (lag) terms are jointly zero, from residual sums of squares."""
    df_diff = int(full.res.df_model - restricted.res.df_model)
    f = ((restricted.res.ssr - full.res.ssr) / df_diff) / (full.res.ssr / full.df_resid)
    return {
        "f": round(float(f), 2),
        "p_value": float(stats.f.sf(f, df_diff, full.df_resid)),
        "df_diff": df_diff,
    }


def _sample(idx: np.ndarray, max_rows: int | None, seed: int = 0) -> np.ndarray:
    if max_rows and len(idx) > max_rows:
        return np.sort(np.random.default_rng(seed).choice(idx, max_rows, replace=False))
    return idx


def _cv(df: pd.DataFrame, cols: list[str], cfg: Config, y: np.ndarray) -> dict:
    scores = []
    for tr, te in rolling_origin_splits(df["ts_utc"], cfg.model.n_splits, cfg.model.gap_hours):
        tr = _sample(tr, cfg.model.max_train_rows)
        m = FixedEffectsLogOLS(cfg.model.target_transform).fit(
            df.loc[tr, cols], y[tr], df.loc[tr, "station_id"], robust=False
        )
        scores.append(regression_metrics(y[te], m.predict(df.loc[te, cols], df.loc[te, "station_id"]))["r2"])
    return {
        "r2_mean": round(float(np.mean(scores)), 4),
        "r2_std": round(float(np.std(scores)), 4),
        "folds": [round(s, 4) for s in scores],
    }


def residual_ccf(df: pd.DataFrame, resid: pd.Series, var: str, max_lag: int = 48) -> list[float]:
    """Mean over stations of corr(residual_t, var_{t-k}) on the hold-out block.

    If the baseline missed a delayed effect, its residuals still correlate with past meteorology.
    A good lagged model should leave residuals close to zero correlation at every lag.
    """
    curves = []
    frame = df.loc[resid.index, ["station_id", "ts_utc", var]].assign(r=resid)
    for _, g in frame.groupby("station_id"):
        g = g.set_index("ts_utc").sort_index()
        full = g.reindex(pd.date_range(g.index.min(), g.index.max(), freq="h"))
        pair = full[["r", var]].interpolate(limit=3).dropna()
        if len(pair) > 24 * 14:
            curves.append(ccf(pair["r"].to_numpy(), pair[var].to_numpy(), adjusted=False, nlags=max_lag + 1))
    return np.round(np.mean(curves, axis=0), 4).tolist() if curves else []


def run_regression(cfg: Config) -> dict:
    panel = pd.read_parquet(cfg.paths.features / "panel.parquet")
    df, base_cols, lag_cols = model_frame(panel, cfg.features)
    del panel
    y = df["pm25"].to_numpy(dtype="float64")
    log.info(
        "model frame: %d rows, %d stations, %d baseline / %d lagged features (+ station fixed effects)",
        len(df),
        df["station_id"].nunique(),
        len(base_cols),
        len(lag_cols),
    )

    tr, te = holdout_split(df["ts_utc"], cfg.model.holdout_fraction, cfg.model.gap_hours)
    tr = _sample(tr, cfg.model.max_train_rows)
    results: dict = {
        "n_rows": len(df),
        "n_train": len(tr),
        "n_test": len(te),
        "n_stations": int(df["station_id"].nunique()),
        "test_start": str(df.loc[te, "ts_utc"].min()),
        "test_end": str(df.loc[te, "ts_utc"].max()),
        "baseline_features": base_cols,
        "lag_features": [c for c in lag_cols if c not in base_cols],
    }
    preds = df.loc[te, ["station_id", "ts_utc", "pm25"]].copy()
    g_tr, g_te = df.loc[tr, "station_id"], df.loc[te, "station_id"]

    fitted = {}
    for name, cols in (("baseline", base_cols), ("lagged", lag_cols)):
        model = FixedEffectsLogOLS(cfg.model.target_transform).fit(df.loc[tr, cols], y[tr], g_tr)
        p = model.predict(df.loc[te, cols], g_te)
        preds[f"pred_{name}"] = p
        results[name] = {
            "holdout": regression_metrics(y[te], p),
            "cv": _cv(df, cols, cfg, y),
            "aic": round(float(model.res.aic), 1),
            "bic": round(float(model.res.bic), 1),
            "train_within_r2_log": round(float(model.res.rsquared), 4),
        }
        fitted[name] = model
        log.info(
            "%-8s hold-out R2=%.3f  CV R2=%.3f +/- %.3f",
            name,
            results[name]["holdout"]["r2"],
            results[name]["cv"]["r2_mean"],
            results[name]["cv"]["r2_std"],
        )

    results["nested_f_test"] = nested_f_test(fitted["baseline"], fitted["lagged"])
    log_y = np.log1p(preds["pm25"])
    results["residual_ccf"] = {
        name: {v: residual_ccf(df, log_y - np.log1p(preds[f"pred_{name}"]), v) for v in cfg.features.met_vars}
        for name in ("baseline", "lagged")
    }
    results["r2_gain_holdout"] = round(
        results["lagged"]["holdout"]["r2"] - results["baseline"]["holdout"]["r2"], 4
    )

    if cfg.model.hgb_reference:
        codes = df["station_id"].astype("category").cat.codes.rename("station_code")
        Xh = pd.concat([df[lag_cols], codes], axis=1)
        hgb = HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.08,
            max_leaf_nodes=63,
            categorical_features=[Xh.shape[1] - 1],
            random_state=0,
        )
        hgb.fit(Xh.loc[tr], np.log1p(y[tr]))
        p = np.expm1(hgb.predict(Xh.loc[te]))
        preds["pred_hgb"] = p
        results["hgb_reference"] = {"holdout": regression_metrics(y[te], p)}
        log.info("HGB reference hold-out R2=%.3f", results["hgb_reference"]["holdout"]["r2"])

    per_station = preds.groupby("station_id").apply(
        lambda g: pd.Series(
            {
                "r2_baseline": regression_metrics(g["pm25"].values, g["pred_baseline"].values)["r2"],
                "r2_lagged": regression_metrics(g["pm25"].values, g["pred_lagged"].values)["r2"],
                "n": len(g),
            }
        ),
        include_groups=False,
    )
    results["per_station_r2_lagged_median"] = round(float(per_station["r2_lagged"].median()), 4)
    results["stations_improved_pct"] = round(
        100 * float((per_station["r2_lagged"] > per_station["r2_baseline"]).mean()), 1
    )

    res = fitted["lagged"].res
    ci = res.conf_int()
    coef = pd.DataFrame(
        {"coef": res.params, "ci_low": ci[0], "ci_high": ci[1], "p_value": res.pvalues}
    ).round(5)
    coef = coef[[c.split("_")[0] in {"rh", "ws", "temp", "calm"} for c in coef.index]]

    out = cfg.paths.reports / "tables"
    out.mkdir(parents=True, exist_ok=True)
    coef.to_csv(out / "lagged_model_met_coefficients.csv")
    per_station.round(4).to_csv(out / "per_station_r2.csv")
    preds.to_parquet(cfg.paths.features / "holdout_predictions.parquet")
    write_json(results, out / "regression_results.json")
    update_metrics(
        cfg.paths.reports / "metrics.json",
        "regression",
        {
            "baseline_r2_holdout": results["baseline"]["holdout"]["r2"],
            "lagged_r2_holdout": results["lagged"]["holdout"]["r2"],
            "baseline_r2_cv": results["baseline"]["cv"]["r2_mean"],
            "lagged_r2_cv": results["lagged"]["cv"]["r2_mean"],
            "r2_gain_holdout": results["r2_gain_holdout"],
            "baseline_rmse_holdout": results["baseline"]["holdout"]["rmse"],
            "lagged_rmse_holdout": results["lagged"]["holdout"]["rmse"],
            "f_test_p_value": results["nested_f_test"]["p_value"],
            "hgb_r2_holdout": results.get("hgb_reference", {}).get("holdout", {}).get("r2"),
            "stations_improved_pct": results["stations_improved_pct"],
            "n_rows": results["n_rows"],
        },
    )
    return results
