"""Step 4 (§7.1-7.3): design matrices, benchmarks, Ridge, LightGBM, tuning, Duan smearing.

Conventions
* Target y = log1p(revenue in 2017 $) (column `log_revenue`).
* Budget: a budget counts only if it is credible (>= $10k). Non-credible budgets (0 or tiny) are
  treated as unknown: `budget_unknown` = 1 and log budget is imputed with the fit-set median.
* Everything fitted (imputation medians, major-studio list, scaler, cluster one-hots, tiers) uses the
  fit films only. Feature sets come from `features.FEATURE_SETS`; columns marked * are per origin.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import config, features, genres, scorecard as sc

TARGET = "log_revenue"
MIN_UNKNOWN_FAMILY_N = 30

RIDGE_ALPHAS = [1, 10, 30, 100, 300, 1000, 3000, 10000]
LGBM_BASE = dict(objective="regression", subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                 reg_lambda=1.0, learning_rate=0.03, verbose=-1, n_jobs=2, random_state=config.RANDOM_STATE)
LGBM_GRID = [dict(num_leaves=nl, min_child_samples=mc, n_estimators=ne)
             for nl in (2, 4, 7, 15) for mc in (10, 20, 40, 80) for ne in (150, 300, 600, 1000)]


# ---------------------------------------------------------------------------
# Design matrix
# ---------------------------------------------------------------------------
@dataclass
class Design:
    """Turns films into a numeric matrix for one feature set, fitted on the fit films only."""
    feature_set: str
    medians: dict = field(default_factory=dict)
    majors: list = field(default_factory=list)
    clusters: list = field(default_factory=list)
    columns: list = field(default_factory=list)

    def _raw(self, df: pd.DataFrame, cluster: pd.Series | None) -> pd.DataFrame:
        x = pd.DataFrame(index=df.index)
        for c in features.FEATURE_SETS[self.feature_set]:
            if c == "major_studio*":
                x["major_studio"] = features.major_studio_flag(df, self.majors)
            elif c == "cluster*":
                for k in self.clusters:
                    x[f"cluster_{k}"] = (cluster.reindex(df.index) == k).astype(int)
            elif c == "log_budget_2017":
                x[c] = df[c].where(df["credible_budget"] == 1)
            elif c == "budget_missing":
                x["budget_unknown"] = (df["credible_budget"] != 1).astype(int)
            else:
                x[c] = df[c]
        return x.astype(float)

    def fit(self, fit_df: pd.DataFrame, cluster: pd.Series | None = None) -> "Design":
        if "major_studio*" in features.FEATURE_SETS[self.feature_set]:
            self.majors = features.fit_major_studios(fit_df)
        if cluster is not None:
            self.clusters = sorted(cluster.reindex(fit_df.index).dropna().unique().tolist())
        x = self._raw(fit_df, cluster)
        self.medians = x.median().fillna(0).to_dict()
        self.columns = list(x.columns)
        return self

    def transform(self, df: pd.DataFrame, cluster: pd.Series | None = None) -> pd.DataFrame:
        return self._raw(df, cluster)[self.columns].fillna(self.medians)


# ---------------------------------------------------------------------------
# Models: all expose fit(fit_df, y) / predict(df) on films
# ---------------------------------------------------------------------------
class HistoricalBenchmark:
    """Median log revenue of the film's family x tier cell (tier fallback for thin cells).
    Unknown budget: family median among unknown-budget fit films (all-family if n < 30)."""
    name = "benchmark"

    def __init__(self, family: str, edges: tuple[float, float]):
        self.family, self.edges = family, edges

    def _keys(self, df):
        tier = pd.Series(np.asarray(sc.assign_tier(df, self.edges), dtype=object), index=df.index)
        return df[self.family].astype(str), tier

    def fit(self, fit_df, y):
        fam, tier = self._keys(fit_df)
        d = pd.DataFrame({"fam": fam, "tier": tier, "y": y})
        known, unk = d[d.tier != sc.UNKNOWN], d[d.tier == sc.UNKNOWN]
        cell = known.groupby(["fam", "tier"])["y"].agg(["median", "size"])
        self.cell = cell.loc[cell["size"] >= config.MIN_CELL_N, "median"].to_dict()
        self.tier = known.groupby("tier")["y"].median().to_dict()
        uf = unk.groupby("fam")["y"].agg(["median", "size"])
        self.unk_family = uf.loc[uf["size"] >= MIN_UNKNOWN_FAMILY_N, "median"].to_dict()
        self.unk_all = float(unk["y"].median())
        self.overall = float(d["y"].median())
        return self

    def predict(self, df):
        fam, tier = self._keys(df)
        out = []
        for f, t in zip(fam, tier):
            if t == sc.UNKNOWN:
                out.append(self.unk_family.get(f, self.unk_all))
            elif f != genres.OTHER and (f, t) in self.cell:
                out.append(self.cell[(f, t)])
            else:
                out.append(self.tier.get(t, self.overall))
        return np.array(out)


class ConstantBaseline:
    """Input-independent baseline: every film gets the median log revenue of the fit films."""
    name = "constant"

    def fit(self, fit_df, y):
        self.value = float(np.median(y))
        return self

    def predict(self, df):
        return np.full(len(df), self.value)


def decay_weights(years: pd.Series, half_life: float) -> np.ndarray:
    """Time-decay sample weights: a film `half_life` years older than the newest fit film counts half."""
    return 0.5 ** ((years.max() - years.to_numpy()) / half_life)


class DesignModel:
    """A sklearn / LightGBM regressor on a Design (fitted on the fit films).

    half_life: if set, fit films are weighted by decay_weights (estimator must accept sample_weight).
    """

    def __init__(self, name: str, feature_set: str, make_estimator, half_life: float | None = None):
        self.name, self.feature_set, self.make_estimator = name, feature_set, make_estimator
        self.half_life = half_life

    def fit(self, fit_df, y, cluster=None):
        self.design = Design(self.feature_set).fit(fit_df, cluster)
        self.cluster = cluster
        kw = {"sample_weight": decay_weights(fit_df["year"], self.half_life)} if self.half_life else {}
        self.est = self.make_estimator().fit(self.design.transform(fit_df, cluster), y, **kw)
        self.make_estimator = None   # factory is a lambda: drop it so the fitted model pickles
        return self

    def predict(self, df):
        return self.est.predict(self.design.transform(df, self.cluster))

    def X(self, df):
        return self.design.transform(df, self.cluster)


def budget_only():
    return DesignModel("budget_only", "budget_only", LinearRegression)


def ridge(alpha: float, feature_set: str = "main"):
    return DesignModel("ridge" if feature_set == "main" else f"ridge_{feature_set}", feature_set,
                       lambda: make_pipeline(StandardScaler(), Ridge(alpha=alpha)))


def lgbm(params: dict, feature_set: str = "main", half_life: float | None = None, name: str | None = None):
    from lightgbm import LGBMRegressor
    default = "lgbm" if feature_set == "main" else f"lgbm_{feature_set}"
    return DesignModel(name or default, feature_set, lambda: LGBMRegressor(**(LGBM_BASE | params)), half_life)


class Average:
    """Equal-weight average of member forecasts (log scale). Members are fitted independently."""

    def __init__(self, name: str, members: list):
        self.name, self.members = name, members

    def fit(self, fit_df, y):
        for m in self.members:
            m.fit(fit_df, y)
        return self

    def predict(self, df):
        return np.mean([m.predict(df) for m in self.members], axis=0)


features.FEATURE_SETS.setdefault("budget_only", ["log_budget_2017", "budget_missing"])


# ---------------------------------------------------------------------------
# Tuning on films <= 2007 (§7.2)
# ---------------------------------------------------------------------------
def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def tuning_splits(films: pd.DataFrame):
    lo = config.YEAR_WINDOW[0]
    for fit_end, (v0, v1) in config.TUNING_FOLDS:
        fit = films[(films.year >= lo) & (films.year <= fit_end)]
        val = films[(films.year >= v0) & (films.year <= v1)]
        yield fit_end, fit, val


def tune(films: pd.DataFrame, make, grid: list[dict]) -> pd.DataFrame:
    """Mean validation RMSE (log scale) over the frozen expanding-window folds, per grid point."""
    rows = []
    for params in grid:
        scores = [rmse(val[TARGET], make(params).fit(fit, fit[TARGET]).predict(val)) for _, fit, val in tuning_splits(films)]
        rows.append({**params, "rmse_mean": float(np.mean(scores)), **{f"fold_{i + 1}": s for i, s in enumerate(scores)}})
    return pd.DataFrame(rows).sort_values("rmse_mean")


# ---------------------------------------------------------------------------
# Back-transformation (§7.3)
# ---------------------------------------------------------------------------
def smearing_factor(calib_residuals: np.ndarray) -> float:
    """Duan: mean of exp(residual) on the calibration years."""
    return float(np.mean(np.exp(calib_residuals)))


def to_dollars_mean(yhat: np.ndarray, smear: float) -> np.ndarray:
    return np.exp(yhat) * smear - 1


def to_dollars_quantile(yhat_plus_q: np.ndarray) -> np.ndarray:
    """Quantile-preserving back-transform, no smearing (S5 bound, interval endpoints)."""
    return np.exp(yhat_plus_q) - 1
