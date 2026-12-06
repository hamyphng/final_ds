"""Step 3 (§6.1): genre family x budget tier scorecard.

* Budget tiers are tertiles of 2017-dollar budget among credible-budget films of the fit years
  (refit at every origin); films without a credible budget get the tier "Unknown".
* Outcome statistics (multiple, hit rate, P10) use `multiple_ok` films only; revenue
  statistics use every credible-budget film of the cell.
* Thin cells: n (films with a multiple) < MIN_CELL_N -> flagged `thin`, greyed out in figures.
* "Other" is shown as one pooled row outside the family x tier grid.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src import config, genres

TIERS = ["Low", "Mid", "High"]
UNKNOWN = "Unknown"
GRID_FAMILIES = [f for f in genres.FAMILIES if f != genres.OTHER]


# ---------------------------------------------------------------------------
# Tiers
# ---------------------------------------------------------------------------
def fit_tier_edges(fit_df: pd.DataFrame) -> tuple[float, float]:
    """Tertile cut points of budget_2017 among credible-budget fit films."""
    b = fit_df.loc[fit_df["credible_budget"] == 1, "budget_2017"]
    q1, q2 = b.quantile([1 / 3, 2 / 3])
    return float(q1), float(q2)


def assign_tier(df: pd.DataFrame, edges: tuple[float, float]) -> pd.Series:
    q1, q2 = edges
    b = df["budget_2017"]
    tier = np.select([b < q1, b < q2], ["Low", "Mid"], "High")
    tier = pd.Series(tier, index=df.index).where(df["credible_budget"] == 1, UNKNOWN)
    return pd.Categorical(tier, categories=TIERS + [UNKNOWN], ordered=True)


def tier_labels(edges: tuple[float, float]) -> dict[str, str]:
    from src.plots import dollars
    q1, q2 = edges
    return {"Low": f"Low (< {dollars(q1)})", "Mid": f"Mid ({dollars(q1)}–{dollars(q2)})",
            "High": f"High (≥ {dollars(q2)})", UNKNOWN: "Unknown budget"}


def cell_of(family: pd.Series, tier: pd.Series) -> pd.Series:
    """Family x tier cell label; Other is pooled; unknown budget has no cell."""
    fam = family.astype(str)
    t = pd.Series(np.asarray(tier, dtype=object), index=family.index)
    cell = fam + " · " + t
    cell = cell.where(fam != genres.OTHER, genres.OTHER)
    return cell.where(t != UNKNOWN)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def _wquantile(x: np.ndarray, w: np.ndarray, q: float) -> float:
    if len(x) == 0:
        return np.nan
    o = np.argsort(x)
    x, w = x[o], w[o]
    cw = (np.cumsum(w) - 0.5 * w) / w.sum()
    return float(np.interp(q, cw, x))


def outcome_stats(d: pd.DataFrame, weight: str | None = None) -> pd.Series:
    """Scorecard statistics for one group. `d` holds credible-budget films."""
    m = d[d["multiple_ok"] == 1]
    w_all = d[weight].to_numpy() if weight else np.ones(len(d))
    w = m[weight].to_numpy() if weight else np.ones(len(m))
    x = m["multiple"].to_numpy()
    return pd.Series({
        "n": w.sum(),
        "median_revenue": _wquantile(d["revenue_2017"].to_numpy(), w_all, 0.5),
        "median_multiple": _wquantile(x, w, 0.5),
        "q25_multiple": _wquantile(x, w, 0.25),
        "q75_multiple": _wquantile(x, w, 0.75),
        "p10_multiple": _wquantile(x, w, 0.10),
        "hit_rate": float((w * (x >= config.HIT_MULTIPLE)).sum() / w.sum()) if len(x) else np.nan,
    })


def _finish(tab: pd.DataFrame) -> pd.DataFrame:
    tab["iqr_multiple"] = tab["q75_multiple"] - tab["q25_multiple"]
    tab["thin"] = tab["n"] < config.MIN_CELL_N
    return tab


def scorecard(df: pd.DataFrame, family: str, tier: str = "tier") -> dict[str, pd.DataFrame]:
    """Tables by family, by tier, by cell (grid families) and the pooled Other row."""
    d = df[df["credible_budget"] == 1]
    grid = d[d[family] != genres.OTHER]
    out = {
        "family": _finish(d.groupby(family, observed=True).apply(outcome_stats, include_groups=False)
                          .reindex(list(genres.FAMILIES))),
        "tier": _finish(d.groupby(tier, observed=True).apply(outcome_stats, include_groups=False)
                        .reindex(TIERS)),
        "cell": _finish(grid.groupby([family, tier], observed=True).apply(outcome_stats, include_groups=False)
                        .reindex(pd.MultiIndex.from_product([GRID_FAMILIES, TIERS], names=[family, tier]))),
        "other": _finish(outcome_stats(d[d[family] == genres.OTHER]).to_frame(genres.OTHER).T),
    }
    return out


def by_year(df: pd.DataFrame, group: str | None = None) -> pd.DataFrame:
    d = df[df["credible_budget"] == 1]
    keys = ["year"] + ([group] if group else [])
    return _finish(d.groupby(keys, observed=True).apply(outcome_stats, include_groups=False))


# ---------------------------------------------------------------------------
# Fractional genre membership (robustness, §6.1)
# ---------------------------------------------------------------------------
def fractional_long(df: pd.DataFrame) -> pd.DataFrame:
    """One row per film x family, weight = (number of the film's genres in that family) / k."""
    rows = []
    for idx, gl in df["genre_names"].items():
        gl = list(gl) if gl is not None else []
        if not gl:
            rows.append((idx, genres.OTHER, 1.0))
            continue
        fams = pd.Series([genres.family_of(g) for g in gl]).value_counts() / len(gl)
        rows += [(idx, f, w) for f, w in fams.items()]
    long = pd.DataFrame(rows, columns=["_idx", "family_frac", "weight"])
    return long.merge(df, left_on="_idx", right_index=True).drop(columns="_idx")


def fractional_scorecard(df: pd.DataFrame, tier: str = "tier") -> dict[str, pd.DataFrame]:
    long = fractional_long(df[df["credible_budget"] == 1])
    grid = long[long["family_frac"] != genres.OTHER]
    fam = long.groupby("family_frac").apply(outcome_stats, weight="weight", include_groups=False)
    cell = grid.groupby(["family_frac", tier], observed=True).apply(outcome_stats, weight="weight", include_groups=False)
    return {"family": _finish(fam.reindex(list(genres.FAMILIES))),
            "cell": _finish(cell.reindex(pd.MultiIndex.from_product([GRID_FAMILIES, TIERS])))}


# ---------------------------------------------------------------------------
# Tests: Kruskal-Wallis + epsilon^2, Dunn post-hoc with Holm correction
# ---------------------------------------------------------------------------
def kruskal(d: pd.DataFrame, group: str, value: str = "log_multiple") -> dict:
    d = d.dropna(subset=[group, value])
    samples = [g[value].to_numpy() for _, g in d.groupby(group, observed=True) if len(g)]
    h, p = stats.kruskal(*samples)
    n = sum(len(s) for s in samples)
    return {"groups": len(samples), "n": n, "H": float(h), "p": float(p), "epsilon2": float(h / (n - 1))}


def dunn_holm(d: pd.DataFrame, group: str, value: str = "log_multiple") -> pd.DataFrame:
    import scikit_posthocs as sp
    d = d.dropna(subset=[group, value])
    d = d.assign(**{group: d[group].astype(str)})
    return sp.posthoc_dunn(d, val_col=value, group_col=group, p_adjust="holm")
