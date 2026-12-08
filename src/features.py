"""Step 2 (§5): feature construction.

Origin-independent features are built once here (timing, genres, origin, runtime, franchise,
track records, extended counts). They only use information dated >= HISTORY_GAP_DAYS before
each film, so they are valid for every origin. Features that are *fitted* (imputation, budget
tiers, the major-studio list, encodings) are fitted per origin in Step 4; `fit_major_studios`
and `major_studio_flag` are the helpers for the company flag.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src import config, genres

GAP = pd.Timedelta(days=config.HISTORY_GAP_DAYS)
CREW_DEPARTMENTS = ["Directing", "Writing", "Production", "Sound", "Art", "Camera", "Editing",
                    "Costume & Make-Up", "Visual Effects", "Crew", "Lighting"]


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


GENRE_COLUMNS = [f"g_{slug(g)}" for g in genres.ALL_GENRES]


# ---------------------------------------------------------------------------
# Core look-ahead-safe history aggregation
# ---------------------------------------------------------------------------
def prior_stats(targets: pd.DataFrame, history: pd.DataFrame, key: str,
                value: str | None = None, gap: pd.Timedelta = GAP) -> pd.DataFrame:
    """For each target film, aggregate history films that share `key` and were released >= `gap` earlier.

    targets: columns id, release_dt, key   (one row per film x key value)
    history: columns id, release_dt, key[, value]
    Returns one row per target id: n_prior (distinct earlier films) and, if `value` is given,
    mean_prior / max_prior of `value` over those films. A film never counts as its own history.
    Targets without a release date get no history.
    """
    cols = ["id", "release_dt", key] + ([value] if value else [])
    t = targets[["id", "release_dt", key]].dropna()
    h = history[cols].dropna(subset=["release_dt", key]).rename(columns={"id": "hist_id", "release_dt": "hist_dt"})
    pairs = t.merge(h, on=key)
    pairs = pairs[(pairs["hist_dt"] <= pairs["release_dt"] - gap) & (pairs["hist_id"] != pairs["id"])]
    pairs = pairs.drop_duplicates(["id", "hist_id"])  # a film shared by two people counts once
    agg = {"n_prior": ("hist_id", "nunique")}
    if value:
        agg |= {"mean_prior": (value, "mean"), "max_prior": (value, "max")}
    return pairs.groupby("id").agg(**agg)


def _explode(df: pd.DataFrame, list_col: str, key: str) -> pd.DataFrame:
    return df[["id", "release_dt", list_col]].explode(list_col).rename(columns={list_col: key}).dropna(subset=[key])


# ---------------------------------------------------------------------------
# Feature groups (§5.2)
# ---------------------------------------------------------------------------
def timing_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df["release_dt"]
    month = d.dt.month
    holiday = ((month == 11) & (d.dt.day >= 15)) | (month == 12)   # Thanksgiving to Christmas
    return pd.DataFrame({
        "release_year": df["year"].astype("float"),
        "release_month": month,
        "release_quarter": d.dt.quarter,
        "release_weekday": d.dt.weekday,
        "month_sin": np.sin(2 * np.pi * month / 12),
        "month_cos": np.cos(2 * np.pi * month / 12),
        "summer": month.between(5, 8).astype("float"),
        "holiday": holiday.astype("float").where(d.notna()),
    }, index=df.index)


def genre_features(df: pd.DataFrame) -> pd.DataFrame:
    g = df["genre_names"]
    out = pd.DataFrame({col: g.map(lambda l, name=name: int(name in l))
                        for col, name in zip(GENRE_COLUMNS, genres.ALL_GENRES)}, index=df.index)
    out["n_genres"] = g.map(len)
    out["primary_first"] = g.map(genres.primary_first_listed)
    out["primary_priority"] = g.map(genres.primary_priority)
    out["family_first"] = out["primary_first"].map(genres.family_of)
    out["family_priority"] = out["primary_priority"].map(genres.family_of)
    return out


def origin_features(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "lang_en": (df["original_language"] == "en").astype(int),
        "us_production": df["country_codes"].map(lambda c: int("US" in c)),
        "n_countries": df["country_codes"].map(len),
        "n_spoken_languages": df["n_spoken_languages"],
    }, index=df.index)


def runtime_features(df: pd.DataFrame) -> pd.DataFrame:
    rt = df["runtime"].where(df["runtime"] > 0)   # 0 = unknown; median-imputed per origin later
    return pd.DataFrame({"runtime": rt, "runtime_missing": rt.isna().astype(int)}, index=df.index)


def company_features(df: pd.DataFrame, aliases: dict[str, str]) -> pd.DataFrame:
    norm = df["company_names"].map(lambda c: sorted({aliases.get(x, x) for x in c}))
    return pd.DataFrame({"companies_norm": norm, "n_companies": norm.map(len)}, index=df.index)


def franchise_features(df: pd.DataFrame, all_dates: pd.DataFrame, train_outcomes: pd.DataFrame) -> pd.DataFrame:
    """is_sequel / collection_prior_films from both files' dates; prior mean log revenue from train only."""
    targets = df[["id", "release_dt", "collection_id"]]
    counts = prior_stats(targets, all_dates, "collection_id")
    outcome = prior_stats(targets, train_outcomes, "collection_id", value="log_revenue")
    out = pd.DataFrame(index=df.index)
    out["collection_prior_films"] = df["id"].map(counts["n_prior"]).fillna(0).astype(int)
    out["is_sequel"] = (out["collection_prior_films"] > 0).astype(int)
    out["collection_prior_mean_logrev"] = df["id"].map(outcome["mean_prior"])
    return out


def track_record_features(df: pd.DataFrame, train_outcomes_people: pd.DataFrame) -> pd.DataFrame:
    """Director and top-3 billed cast: earlier train films (>= 28 days), mean / max log revenue, no_history.

    Films with credits_missing get NaN (imputed later), not no_history (§4.4 rule 7).
    """
    out = pd.DataFrame(index=df.index)
    for role, list_col in (("dir", "director_ids"), ("cast", "top_cast_ids")):
        targets = _explode(df, list_col, "person")
        hist = _explode(train_outcomes_people, list_col, "person").merge(
            train_outcomes_people[["id", "log_revenue"]], on="id")
        st = prior_stats(targets, hist, "person", value="log_revenue")
        n = df["id"].map(st["n_prior"]).fillna(0)
        has_people = df[list_col].map(len) > 0
        out[f"{role}_prior_films"] = n.where(has_people)
        out[f"{role}_prior_mean_logrev"] = df["id"].map(st["mean_prior"])
        out[f"{role}_prior_max_logrev"] = df["id"].map(st["max_prior"])
        out[f"{role}_no_history"] = ((n == 0) & has_people).astype(int)
    return out


def extended_features(df: pd.DataFrame) -> pd.DataFrame:
    """Cast / crew size counts: Extended sensitivity model only (§5.3)."""
    out = pd.DataFrame({"n_cast": df["n_cast"], "n_crew": df["n_crew"]}, index=df.index)
    for dept in CREW_DEPARTMENTS:
        out[f"crew_{slug(dept)}"] = df["crew_by_department"].map(lambda c, d=dept: c.get(d, 0))
    return out


# ---------------------------------------------------------------------------
# Time-context features (proposal; sensitivity feature set "main_time")
# ---------------------------------------------------------------------------
LOOKBACK = pd.Timedelta(days=config.MARKET_LOOKBACK_DAYS)
HISTORY_FAMILY_RULE = "first"   # genre family used for genre momentum; follow the spot-check decision


def history_family(genre_names: pd.Series, rule: str = HISTORY_FAMILY_RULE) -> pd.Series:
    pick = genres.primary_first_listed if rule == "first" else genres.primary_priority
    return genre_names.map(lambda g: genres.family_of(pick(list(g))))   # lists may come back from parquet as arrays


def window_sums(target_dt: pd.Series, hist_dt: pd.Series, values: dict, start: pd.Timedelta,
                end: pd.Timedelta) -> dict[str, np.ndarray]:
    """For each target date t, sum each value over history films with t - start <= hist_dt <= t - end.

    `end` may be negative (window reaching after t). Targets without a date get NaN.
    """
    h = hist_dt.to_numpy(dtype="datetime64[ns]")
    keep = ~np.isnat(h)
    order = np.argsort(h[keep], kind="stable")
    h = h[keep][order]
    t = target_dt.to_numpy(dtype="datetime64[ns]")
    nat = np.isnat(t)
    t = np.where(nat, np.datetime64("1970-01-01", "ns"), t)
    lo = np.searchsorted(h, t - start.to_timedelta64(), side="left")
    hi = np.maximum(np.searchsorted(h, t - end.to_timedelta64(), side="right"), lo)
    out = {}
    for k, v in values.items():
        c = np.concatenate([[0.0], np.cumsum(np.asarray(v, dtype=float)[keep][order])])
        r = c[hi] - c[lo]
        r[nat] = np.nan
        out[k] = r
    return out


def grouped_window(targets: pd.DataFrame, hist: pd.DataFrame, key: str | None, values: dict[str, str],
                   start: pd.Timedelta, end: pd.Timedelta) -> pd.DataFrame:
    """window_sums within groups of `key` (None = whole market). values: output name -> history column."""
    out = pd.DataFrame(np.nan, index=targets.index, columns=list(values))
    t_groups = targets.groupby(key).groups if key else {None: targets.index}
    for g, idx in t_groups.items():
        hg = hist if key is None else hist[hist[key] == g]
        r = window_sums(targets.loc[idx, "release_dt"], hg["release_dt"],
                        {k: hg[c].to_numpy() for k, c in values.items()}, start, end)
        for k in values:
            out.loc[idx, k] = r[k]
    return out


def latest_prior(targets: pd.DataFrame, history: pd.DataFrame, key: str, value: str | None = None,
                 gap: pd.Timedelta = GAP) -> pd.DataFrame:
    """Most recent history film sharing `key` released >= gap before each target: last_dt[, last_value]."""
    cols = ["id", "release_dt", key] + ([value] if value else [])
    t = targets[["id", "release_dt", key]].dropna()
    h = history[cols].dropna(subset=["release_dt", key] + ([value] if value else []))
    pairs = t.merge(h.rename(columns={"id": "hist_id", "release_dt": "hist_dt"}), on=key)
    pairs = pairs[(pairs["hist_dt"] <= pairs["release_dt"] - gap) & (pairs["hist_id"] != pairs["id"])]
    last = pairs.sort_values("hist_dt").groupby("id").last()
    out = pd.DataFrame({"last_dt": last["hist_dt"]})
    if value:
        out["last_value"] = last[value]
    return out


def time_context_features(df: pd.DataFrame, all_films: pd.DataFrame, train_outcomes: pd.DataFrame) -> pd.DataFrame:
    """Rolling market and genre history, budget relative to its era, release crowding, recency.

    * Outcome-based (train films only, released LOOKBACK to 28 days before): market mean log revenue
      and hit rate; genre-family mean log revenue and hit rate relative to the market (shrunk toward
      the market with MARKET_SHRINK_N pseudo-films) and its change against the 3 years before.
    * Outcome-free (both files): genre-family share of recent releases, log budget minus the recent
      mean credible log budget, films released within +/- COMPETITION_DAYS (all, same family,
      big-budget), years since the previous collection film and since the director's previous film.
    No feature uses a film's own outcome or any outcome released < 28 days before it.
    """
    k, gap, one_day = config.MARKET_SHRINK_N, GAP, pd.Timedelta(days=1)
    comp = pd.Timedelta(days=config.COMPETITION_DAYS)
    tgt = pd.DataFrame({"release_dt": df["release_dt"], "fam": history_family(df["genre_names"])}, index=df.index)

    h = train_outcomes.dropna(subset=["log_revenue"])
    h = pd.DataFrame({
        "release_dt": h["release_dt"], "fam": history_family(h["genre_names"]), "one": 1.0,
        "lr": h["log_revenue"], "nm": (h["multiple_ok"] == 1).astype(float),
        "hit": ((h["multiple_ok"] == 1) & (h["multiple"] >= config.HIT_MULTIPLE)).astype(float),
    })
    V = {"n": "one", "lr": "lr", "nm": "nm", "hit": "hit"}

    def rates(start, end):
        m = grouped_window(tgt, h, None, V, start, end)
        f = grouped_window(tgt, h, "fam", V, start, end)
        m_lr, m_hit = m["lr"] / m["n"], m["hit"] / m["nm"]
        f_lr = (f["lr"] + k * m_lr) / (f["n"] + k)
        f_hit = (f["hit"] + k * m_hit) / (f["nm"] + k)
        return m, f, m_lr, m_hit, f_lr - m_lr, f_hit - m_hit

    m, f, m_lr, m_hit, rel_lr, rel_hit = rates(LOOKBACK, gap)
    *_, rel_lr_prev, _ = rates(2 * LOOKBACK, LOOKBACK)

    out = pd.DataFrame(index=df.index)
    out["mkt_n_3y"], out["fam_n_3y"] = m["n"], f["n"]              # diagnostics (sample sizes)
    out["mkt_mean_logrev_3y"], out["mkt_hit_rate_3y"] = m_lr, m_hit
    out["fam_rel_logrev_3y"], out["fam_rel_hit_3y"] = rel_lr, rel_hit
    out["fam_rel_logrev_trend"] = rel_lr - rel_lr_prev

    # Outcome-free: both files
    p = pd.DataFrame({
        "release_dt": all_films["release_dt"], "fam": history_family(all_films["genre_names"]), "one": 1.0,
        "cred": (all_films["credible_budget"] == 1).astype(float),
        "lb": all_films["log_budget_2017"].where(all_films["credible_budget"] == 1).fillna(0.0),
        "big": ((all_films["credible_budget"] == 1) & (all_films["budget_2017"] >= config.BIG_BUDGET_2017)).astype(float),
    })
    sup_all = grouped_window(tgt, p, None, {"n": "one", "cred": "cred", "lb": "lb"}, LOOKBACK, one_day)
    sup_fam = grouped_window(tgt, p, "fam", {"n": "one"}, LOOKBACK, one_day)
    out["fam_share_3y"] = sup_fam["n"] / sup_all["n"]
    credible = df["credible_budget"] == 1
    out["budget_rel_3y"] = (df["log_budget_2017"] - sup_all["lb"] / sup_all["cred"]).where(credible)

    # Release crowding (+/- 14 days); the film itself is in the pool, so remove it once
    self_big = (credible & (df["budget_2017"] >= config.BIG_BUDGET_2017)).astype(float)
    c_all = grouped_window(tgt, p, None, {"n": "one", "big": "big"}, comp, -comp)
    c_fam = grouped_window(tgt, p, "fam", {"n": "one"}, comp, -comp)
    out["comp_n_pm14d"] = c_all["n"] - 1
    out["comp_same_family_pm14d"] = c_fam["n"] - 1
    out["comp_big_pm14d"] = c_all["big"] - self_big

    # Recency: previous collection film (dates from both files, outcome from train) and director's previous film
    years = lambda last: (df["release_dt"] - df["id"].map(last)).dt.days / 365.25
    coll_dates = latest_prior(df, all_films, "collection_id")
    coll_out = latest_prior(df, train_outcomes, "collection_id", value="log_revenue")
    out["coll_years_since_prev"] = years(coll_dates["last_dt"])
    out["coll_prev_logrev"] = df["id"].map(coll_out["last_value"])
    dir_dates = latest_prior(_explode(df, "director_ids", "person"),
                             _explode(all_films, "director_ids", "person"), "person")
    out["dir_years_since_last"] = years(dir_dates["last_dt"])
    return out


# ---------------------------------------------------------------------------
# Per-origin helper (fitted on fit years only, §5.2)
# ---------------------------------------------------------------------------
def fit_major_studios(fit_df: pd.DataFrame, top_n: int = config.MAJOR_STUDIO_TOP_N) -> list[str]:
    return fit_df["companies_norm"].explode().dropna().value_counts().head(top_n).index.tolist()


def major_studio_flag(df: pd.DataFrame, majors: list[str]) -> pd.Series:
    s = set(majors)
    return df["companies_norm"].map(lambda c: int(bool(s.intersection(c))))


# ---------------------------------------------------------------------------
# Feature sets (§5.1, §5.3). Columns marked * are added per origin in Step 4.
# ---------------------------------------------------------------------------
BUDGET = ["log_budget_2017", "budget_missing"]
TIMING = ["release_year", "release_month", "release_quarter", "release_weekday", "summer", "holiday"]
ORIGIN = ["lang_en", "us_production", "n_countries", "n_spoken_languages"]
FRANCHISE = ["is_sequel", "collection_prior_films", "collection_prior_mean_logrev"]
TRACK = [f"{r}_{s}" for r in ("dir", "cast") for s in ("prior_films", "prior_mean_logrev", "prior_max_logrev", "no_history")] + ["credits_missing"]
COMPANY = ["major_studio*", "n_companies"]
RUNTIME = ["runtime", "runtime_missing"]
EXTENDED = ["n_cast", "n_crew"] + [f"crew_{slug(d)}" for d in CREW_DEPARTMENTS]

FEATURE_SETS = {
    "main": BUDGET + FRANCHISE + GENRE_COLUMNS + ["n_genres"] + TIMING + ORIGIN + RUNTIME + COMPANY + TRACK,
    "metadata_only": BUDGET + TIMING + GENRE_COLUMNS + ["is_sequel", "lang_en", "us_production", "n_countries"],
    "minimal": ["release_year", "release_month", "release_quarter"] + GENRE_COLUMNS + ["lang_en", "us_production"],
    "minimal_budget": ["release_year", "release_month", "release_quarter"] + GENRE_COLUMNS + ["lang_en", "us_production"] + BUDGET,
}
FEATURE_SETS["extended"] = FEATURE_SETS["main"] + EXTENDED
FEATURE_SETS["main_cluster"] = FEATURE_SETS["main"] + ["cluster*"]

# Time-context proposal (not in the plan yet). mkt_n_3y / fam_n_3y are diagnostics, not features.
TIME_MARKET = ["mkt_mean_logrev_3y", "mkt_hit_rate_3y"]
TIME_GENRE = ["fam_rel_logrev_3y", "fam_rel_hit_3y", "fam_rel_logrev_trend", "fam_share_3y"]
TIME_BUDGET = ["budget_rel_3y"]
TIME_COMPETITION = ["comp_n_pm14d", "comp_same_family_pm14d", "comp_big_pm14d"]
TIME_RECENCY = ["coll_years_since_prev", "coll_prev_logrev", "dir_years_since_last"]
TIME_CONTEXT = TIME_MARKET + TIME_GENRE + TIME_BUDGET + TIME_COMPETITION + TIME_RECENCY
# Lean set kept after the review in 03_data_explore: the only features with signal beyond budget
# that `main` does not already carry (the others are noise, redundant or a sample-size trend).
TIME_LEAN = ["coll_years_since_prev", "dir_years_since_last", "fam_rel_logrev_trend"]
FEATURE_SETS["main_time"] = FEATURE_SETS["main"] + TIME_LEAN
