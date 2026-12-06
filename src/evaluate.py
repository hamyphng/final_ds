"""Step 5 (§8): rolling-origin harness (fit / calibrate / evaluate) and forecast metrics.

`run_origin` fits every model on one origin's fit years, calibrates on its calibration years
(smearing, Mondrian conformal) and predicts calibration + evaluation films. The returned long
table (one row per film x model) feeds every metric here and, later, Steps 6-8.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src import config, genres, models as md, scorecard as sc
from src.conformal import MondrianConformal

HIT = config.HIT_MULTIPLE


def split_origin(win: pd.DataFrame, fit_end: int, calib: tuple[int, int], evaluate: tuple[int, int] | None):
    fit = win[win.year <= fit_end]
    cal = win[win.year.between(*calib)]
    ev = win[win.year.between(*evaluate)] if evaluate else win.iloc[:0]
    return fit, cal, ev


def cell_hit_rate(fit: pd.DataFrame, df: pd.DataFrame, family: str, edges) -> np.ndarray:
    """Historical benchmark for P(M >= 2): the fit-years hit rate of the film's cell (tier fallback)."""
    f = fit.assign(tier=sc.assign_tier(fit, edges))
    card = sc.scorecard(f, family)
    cell, tier, other = card["cell"], card["tier"], card["other"].iloc[0]
    t = np.asarray(sc.assign_tier(df, edges), dtype=object)
    out = []
    for fam, tt in zip(df[family].astype(str), t):
        if tt == sc.UNKNOWN:
            out.append(np.nan)
        elif fam == genres.OTHER:
            out.append(other["hit_rate"] if not other["thin"] else tier.loc[tt, "hit_rate"])
        elif not cell.loc[(fam, tt), "thin"]:
            out.append(cell.loc[(fam, tt), "hit_rate"])
        else:
            out.append(tier.loc[tt, "hit_rate"])
    return np.array(out, dtype=float)


def run_origin(win: pd.DataFrame, origin: dict, family: str, specs: list, edges, cluster: pd.Series | None = None,
               keep_models: bool = False):
    """origin: {name, fit_end, calib, eval}; specs: list of unfitted models (benchmark built here)."""
    fit, cal, ev = split_origin(win, origin["fit_end"], origin["calib"], origin.get("eval"))
    scored = pd.concat([cal.assign(set="calib"), ev.assign(set="eval")])
    tiers_scored = pd.Series(np.asarray(sc.assign_tier(scored, edges), dtype=object), index=scored.index)
    tiers_cal = tiers_scored[scored.set == "calib"]
    base = pd.DataFrame({
        "id": scored["id"].to_numpy(), "origin": origin["name"], "set": scored["set"].to_numpy(),
        "year": scored["year"].to_numpy(), "family": scored[family].astype(str).to_numpy(), "tier": tiers_scored.to_numpy(),
        "credible": scored["credible_budget"].to_numpy(), "budget": scored["budget_2017"].where(scored["credible_budget"] == 1).to_numpy(),
        "revenue": scored["revenue_2017"].to_numpy(), "y": scored[md.TARGET].to_numpy(),
        "multiple_ok": scored["multiple_ok"].to_numpy(),
        "lang_en": scored["lang_en"].to_numpy(),
        "cluster": cluster.reindex(scored.index).to_numpy() if cluster is not None else np.nan,
        "p_hit_cell": cell_hit_rate(fit, scored, family, edges),
    }, index=scored.index)
    all_models = [md.HistoricalBenchmark(family, edges)] + specs
    out, fitted, conformal_tables = [], {}, []
    for m in all_models:
        use_cluster = getattr(m, "feature_set", "") == "main_cluster"
        if use_cluster:
            m.fit(fit, fit[md.TARGET], cluster=cluster)
        else:
            m.fit(fit, fit[md.TARGET])
        yhat = m.predict(scored)
        r_cal = scored.loc[scored.set == "calib", md.TARGET].to_numpy() - yhat[(scored.set == "calib").to_numpy()]
        smear = md.smearing_factor(r_cal)
        cp = MondrianConformal().fit(tiers_cal, r_cal)
        q = cp.quantiles(tiers_scored)
        d = base.copy()
        d["model"], d["yhat"], d["smear"] = m.name, yhat, smear
        d["lo"], d["hi"], d["lb25"] = yhat + q["lo"].to_numpy(), yhat + q["hi"].to_numpy(), yhat + q["q25"].to_numpy()
        d["R_mean"] = md.to_dollars_mean(yhat, smear)
        d["R_q25"] = md.to_dollars_quantile(d["lb25"].to_numpy())
        d["p_hit"] = cp.p_multiple(yhat, d["budget"].to_numpy(), tiers_scored, HIT)
        out.append(d)
        conformal_tables.append(cp.table().assign(model=m.name, origin=origin["name"], smear=smear))
        if keep_models:
            fitted[m.name] = m
    res = pd.concat(out, ignore_index=True)
    return (res, pd.concat(conformal_tables), fitted) if keep_models else (res, pd.concat(conformal_tables))


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def point_metrics(d: pd.DataFrame) -> pd.Series:
    e = d["y"] - d["yhat"]
    return pd.Series({"n": len(d), "rmsle": float(np.sqrt(np.mean(e ** 2))), "mae_log": float(np.mean(np.abs(e))),
                      "bias": float(e.mean()),
                      "spearman": float(spearmanr(d["y"], d["yhat"])[0]) if len(d) > 2 else np.nan})


def hit_metrics(d: pd.DataFrame) -> pd.Series:
    """Precision / recall of predicted hits (smeared forecast / budget >= 2), credible budgets only."""
    c = d[d["credible"] == 1]
    actual = c["revenue"] / c["budget"] >= HIT
    out = {"n_credible": len(c), "actual_hits": int(actual.sum())}
    rules = {"": c["R_mean"] / c["budget"] >= HIT,                 # plan rule: smeared mean forecast
             "_p50": c["p_hit"] >= 0.5}                             # supplementary: P(M >= 2) >= 0.5
    for suffix, pred in rules.items():
        tp = int((actual & pred).sum())
        out |= {f"predicted_hits{suffix}": int(pred.sum()),
                f"precision{suffix}": tp / pred.sum() if pred.sum() else np.nan,
                f"recall{suffix}": tp / actual.sum() if actual.sum() else np.nan}
    return pd.Series(out)


def coverage_metrics(d: pd.DataFrame) -> pd.Series:
    return pd.Series({"n": len(d), "coverage_80": float(((d["y"] >= d["lo"]) & (d["y"] <= d["hi"])).mean()),
                      "coverage_lb75": float((d["y"] >= d["lb25"]).mean()),
                      "median_width_log": float((d["hi"] - d["lo"]).median()),
                      "median_width_factor": float(np.exp((d["hi"] - d["lo"]).median()))})


def brier(d: pd.DataFrame) -> pd.Series:
    c = d[(d["credible"] == 1) & d["p_hit"].notna()]
    hit = (c["revenue"] / c["budget"] >= HIT).astype(float)
    b_model = float(np.mean((c["p_hit"] - hit) ** 2))
    b_cell = float(np.mean((c["p_hit_cell"] - hit) ** 2))
    return pd.Series({"n": len(c), "hit_rate": hit.mean(), "brier_model": b_model, "brier_cell": b_cell,
                      "brier_skill_vs_cell": 1 - b_model / b_cell})


def dollar_calibration(d: pd.DataFrame) -> pd.Series:
    """Total actual revenue / total smeared mean forecast (1 = calibrated in dollars)."""
    return pd.Series({"n": len(d), "actual_total": d["revenue"].sum(), "forecast_total": d["R_mean"].sum(),
                      "ratio_actual_to_forecast": d["revenue"].sum() / d["R_mean"].sum(),
                      "median_ratio": float(np.median((d["revenue"] + 1) / (d["R_mean"] + 1)))})


def reliability(d: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    c = d[(d["credible"] == 1) & d["p_hit"].notna()].copy()
    c["hit"] = (c["revenue"] / c["budget"] >= HIT).astype(float)
    c["bin"] = np.minimum((c["p_hit"] * bins).astype(int), bins - 1)
    return c.groupby("bin").agg(n=("hit", "size"), mean_p=("p_hit", "mean"), observed=("hit", "mean")).reset_index()


def by(d: pd.DataFrame, keys, fn) -> pd.DataFrame:
    return d.groupby(keys, observed=True).apply(fn, include_groups=False)
