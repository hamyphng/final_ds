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
