"""Step 8 (§11.1, §11.2): map test.csv candidates to origin models A-D (Forward E for 2018+), investment policies
(mandatory / flexible / no-go), pick robustness, and the feature row of a hand-entered hypothetical project.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import config, features, genres, models as md, scorecard as sc
from src.slate import SlateResult, risk_weighted_revenue, solve_slate

BLOCKS = {o["planner"]: tuple(o["eval"]) for o in config.ORIGINS}          # A -> (2010, 2011) ...
BLOCK_LABEL = {k: f"{a}–{str(b)[-2:]}" for k, (a, b) in BLOCKS.items()}    # A -> "2010–11"
FORWARD = config.FORWARD_MODEL["planner"]                                  # "E"


def origin_for_year(year: int) -> str | None:
    """Latest origin whose calibration period ends before `year` (§11.1). None before 2010."""
    for name, (a, b) in BLOCKS.items():
        if a <= year <= b:
            return name
    return FORWARD if year >= 2018 else None


# ---------------------------------------------------------------------------
# Probabilities from calibration residuals (§7.4)
# ---------------------------------------------------------------------------
def p_multiple(yhat, budget, tier, residuals: dict[str, np.ndarray], m: float) -> np.ndarray:
    """P(M >= m) = share of the tier's calibration residuals r with exp(yhat + r) - 1 >= m * B.
    `residuals` maps tier -> residual array, plus key "pooled" (used when the tier has < 30 films)."""
    out = np.full(len(yhat), np.nan)
    for i, (yh, b, t) in enumerate(zip(np.asarray(yhat, float), np.asarray(budget, float), np.asarray(tier, object))):
        if np.isfinite(b) and b > 0:
            r = tier_residuals(residuals, t)
            out[i] = float(np.mean(np.exp(yh + r) - 1 >= m * b))
    return out


def tier_residuals(residuals: dict[str, np.ndarray], tier: str) -> np.ndarray:
    """The tier's calibration residuals, or the pooled ones when the tier has < MIN_CONFORMAL_TIER_N films."""
    r = residuals.get(tier)
    return residuals["pooled"] if r is None or len(r) < config.MIN_CONFORMAL_TIER_N else r


def median_revenue(yhat, tier, residuals: dict[str, np.ndarray]) -> np.ndarray:
    """Calibrated median forecast exp(yhat + median residual of the tier) - 1, in dollars.

    Used instead of the Duan-smeared mean, which overstated revenue 1.4-3x on the held-out blocks
    (07_evaluation §7). The median residual corrects the model's own level bias per tier (06_models §5),
    so the forecast always lies between the 75% lower bound and the top of the 80% interval."""
    return np.array([np.expm1(yh + np.median(tier_residuals(residuals, t)))
                     for yh, t in zip(np.asarray(yhat, float), np.asarray(tier, object))])


# ---------------------------------------------------------------------------
# Investment policies (§11.2)
# ---------------------------------------------------------------------------
@dataclass
class PlanInputs:
    budget: float
    w: float = 0.5
    s: float = config.STUDIO_SHARE
    rho: float | None = config.GENRE_CAP
    h_max: int | None = config.TENTPOLE_CAP
    rho_c: float | None = None
    policy: str = "mandatory"                    # mandatory | flexible | no_go_allowed
    p_min: float = config.NO_GO_P_MIN
    hurdle: float = config.NO_GO_HURDLE


@dataclass
class PlanResult:
    slate: SlateResult
    eligible: np.ndarray
    value: np.ndarray                            # risk-weighted forecast profit per film
    no_go: bool = False
    message: str = ""


def plan(pool: pd.DataFrame, inp: PlanInputs, lock=None, exclude=None) -> PlanResult:
    """pool columns: budget, R_med, R_q25, family, tier, cluster, p_breakeven (P(M >= 1/s))."""
    r_tilde = risk_weighted_revenue(pool["R_med"], pool["R_q25"], inp.w)
    value = inp.s * r_tilde - pool["budget"].to_numpy()
    n = len(pool)
    exclude = np.zeros(n, bool) if exclude is None else np.asarray(exclude, bool).copy()
    lock = np.zeros(n, bool) if lock is None else np.asarray(lock, bool)
    eligible = np.ones(n, bool)
    if inp.policy == "no_go_allowed":
        eligible = (pool["p_breakeven"].fillna(0).to_numpy() >= inp.p_min) | lock
        exclude = exclude | ~eligible
    floor = config.SPEND_FLOOR if inp.policy == "mandatory" else 0.0
    if inp.policy != "mandatory":
        # flexible: films with a negative contribution never help, so they are dropped unless locked
        exclude = exclude | ((value < 0) & ~lock)
    res = solve_slate(pool["budget"], value, pool["family"], pool["tier"], inp.budget, cluster=pool.get("cluster"),
                      floor=floor, rho=inp.rho, h_max=inp.h_max, rho_c=inp.rho_c, lock=lock, exclude=exclude)
    out = PlanResult(res, eligible, value)
    if inp.policy == "no_go_allowed":
        roc = res.value / res.spend if res.spend > 0 else -np.inf
        if res.status == "infeasible" or res.selected.sum() == 0 or roc < inp.hurdle:
            out.no_go = True
            out.message = (f"No slate passes the hurdles (P(M ≥ 1/s) ≥ {inp.p_min:.0%} per film and risk-weighted "
                           f"return on capital ≥ {inp.hurdle:.0%}). Recommendation: invest nothing this period.")
    return out


def pick_robustness(pool: pd.DataFrame, inp: PlanInputs, lock=None, exclude=None, n: int = config.PICK_ROBUSTNESS_RESOLVES,
                    frac: float = config.SUBSAMPLE_FRACTION, seed: int = config.RANDOM_STATE) -> np.ndarray:
    """Share of `n` re-solves on random 80% subsamples of the pool that include each film (budget scaled to the subsample)."""
    rng = np.random.default_rng(seed)
    total = pool["budget"].sum()
    hits = np.zeros(len(pool))
    seen = np.zeros(len(pool))
    lock = np.zeros(len(pool), bool) if lock is None else np.asarray(lock, bool)
    exclude = np.zeros(len(pool), bool) if exclude is None else np.asarray(exclude, bool)
    for _ in range(n):
        idx = np.sort(rng.choice(len(pool), size=max(1, int(round(frac * len(pool)))), replace=False))
        sub = pool.iloc[idx]
        sub_inp = PlanInputs(**{**inp.__dict__, "budget": inp.budget * sub["budget"].sum() / total})
        r = plan(sub, sub_inp, lock[idx], exclude[idx])
        seen[idx] += 1
        if not r.no_go:
            hits[idx] += r.slate.selected
    return np.divide(hits, seen, out=np.full(len(pool), np.nan), where=seen > 0)


# ---------------------------------------------------------------------------
# Hand-entered hypothetical project -> one-row feature frame (§11.2, page 2)
# ---------------------------------------------------------------------------
def hypothetical_row(*, title: str, release_date: pd.Timestamp, genre_names: list[str], budget_2017: float | None,
                     runtime: float | None, lang_en: bool, us_production: bool, major_studio: bool, majors: list[str],
                     n_companies: int, is_sequel: bool, collection_prior_films: int, collection_prior_mean_rev: float | None,
                     dir_prior_films: int, dir_prior_mean_rev: float | None, cast_prior_films: int,
                     cast_prior_mean_rev: float | None) -> pd.DataFrame:
    """Build the columns every feature set and the clustering read. Unknown inputs stay NaN and are imputed
    with the origin's fit-set medians, exactly as for real films. Revenues are 2017 $ (converted to log1p)."""
    def lg(v):
        return np.log1p(v) if v is not None and v > 0 else np.nan
    d = pd.Timestamp(release_date)
    credible = budget_2017 is not None and budget_2017 >= config.TINY_MONEY
    row = {
        "id": -1, "title": title, "file": "hypothetical", "year": d.year,
        "release_dt": d, "credible_budget": int(credible),
        "budget_2017": budget_2017 if credible else np.nan,
        "log_budget_2017": np.log1p(budget_2017) if credible else np.nan,
        "budget_missing": int(not credible),
        "genre_names": list(genre_names),
        # timing
        "release_year": float(d.year), "release_month": d.month, "release_quarter": d.quarter,
        "release_weekday": d.weekday(), "month_sin": np.sin(2 * np.pi * d.month / 12),
        "month_cos": np.cos(2 * np.pi * d.month / 12), "summer": float(5 <= d.month <= 8),
        "holiday": float((d.month == 11 and d.day >= 15) or d.month == 12),
        # origin
        "lang_en": int(lang_en), "us_production": int(us_production), "n_countries": 1, "n_spoken_languages": 1,
        "runtime": runtime if runtime else np.nan, "runtime_missing": int(not runtime),
        "companies_norm": ([majors[0]] if major_studio and majors else ["(independent)"]) + [f"(co-producer {k})" for k in range(max(n_companies - 1, 0))],
        "n_companies": max(n_companies, 1),
        # franchise and track records
        "is_sequel": int(is_sequel), "collection_prior_films": collection_prior_films if is_sequel else 0,
        "collection_prior_mean_logrev": lg(collection_prior_mean_rev) if is_sequel else np.nan,
        "dir_prior_films": dir_prior_films, "dir_prior_mean_logrev": lg(dir_prior_mean_rev),
        "dir_prior_max_logrev": lg(dir_prior_mean_rev), "dir_no_history": int(dir_prior_films == 0),
        "cast_prior_films": cast_prior_films, "cast_prior_mean_logrev": lg(cast_prior_mean_rev),
        "cast_prior_max_logrev": lg(cast_prior_mean_rev), "cast_no_history": int(cast_prior_films == 0),
        "credits_missing": 0,
    }
    for col, name in zip(features.GENRE_COLUMNS, genres.ALL_GENRES):
        row[col] = int(name in genre_names)
    row["n_genres"] = len(genre_names)
    row["primary_first"] = genres.primary_first_listed(genre_names)
    row["primary_priority"] = genres.primary_priority(genre_names)
    row["family_first"] = genres.family_of(row["primary_first"])
    row["family_priority"] = genres.family_of(row["primary_priority"])
    return pd.DataFrame([row])


def score_lgbm(model: md.DesignModel, df: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    """Log-scale forecast and exact TreeSHAP contributions (LightGBM pred_contrib; last column = base value)."""
    X = model.X(df)
    yhat = model.est.predict(X)
    contrib = model.est.predict(X, pred_contrib=True)
    return yhat, pd.DataFrame(contrib, columns=list(X.columns) + ["base_value"], index=df.index)


def tier_of(df: pd.DataFrame, edges: tuple[float, float]) -> np.ndarray:
    return np.asarray(sc.assign_tier(df, edges), dtype=object)
