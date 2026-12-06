"""Read raw Kaggle CSVs, parse JSON-like columns (ast.literal_eval) and m/d/yy dates (Step 1, §2, §4.4 rule 3)."""
from __future__ import annotations

import ast
from collections import Counter

import numpy as np
import pandas as pd

from src import config

JSON_COLUMNS = [
    "belongs_to_collection", "genres", "production_companies", "production_countries",
    "spoken_languages", "Keywords", "cast", "crew",
]


def load_raw(name: str) -> pd.DataFrame:
    """Load data/raw/<name>.csv ('train' or 'test') exactly as downloaded."""
    return pd.read_csv(config.RAW / f"{name}.csv", encoding="utf-8-sig")


def parse_json(value) -> list[dict]:
    """Parse one JSON-like cell. Missing or malformed values become an empty list."""
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        parsed = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return []
    return parsed if isinstance(parsed, list) else []


def names(series: pd.Series, key: str = "name") -> pd.Series:
    """List of `key` values per row of a JSON-like column."""
    return series.map(lambda v: [d.get(key) for d in parse_json(v)])


def parse_release_date(series: pd.Series, pivot: int = config.TWO_DIGIT_PIVOT) -> pd.DataFrame:
    """Parse m/d/yy with an explicit century rule: yy > pivot -> 19yy, else 20yy.

    Returns columns `year_raw` (Int64) and `date_raw` (datetime64). This is the
    *uncorrected* parse; manual year corrections are applied in cleaning.
    """
    parts = series.astype(object).str.split("/", expand=True)
    month = pd.to_numeric(parts[0], errors="coerce").astype(float)
    day = pd.to_numeric(parts[1], errors="coerce").astype(float)
    yy = pd.to_numeric(parts[2], errors="coerce").astype(float)
    year = pd.Series(np.where(yy > pivot, 1900 + yy, 2000 + yy), index=series.index)
    year = year.where(yy.notna()).astype("Int64")
    date = pd.to_datetime(
        pd.DataFrame({"year": year, "month": month, "day": day}).astype("float"),
        errors="coerce",
    )
    return pd.DataFrame({"year_raw": year, "date_raw": date})


def add_parsed_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add parsed helper columns used by the audit and by prepare.py. Raw columns are untouched."""
    out = df.copy()
    out[["year_raw", "date_raw"]] = parse_release_date(out["release_date"])
    out["genre_names"] = names(out["genres"])
    out["company_names"] = names(out["production_companies"])
    out["country_codes"] = names(out["production_countries"], "iso_3166_1")
    out["collection_id"] = out["belongs_to_collection"].map(
        lambda v: (parse_json(v) or [{}])[0].get("id")
    ).astype("Int64")
    cast = out["cast"].map(parse_json)
    crew = out["crew"].map(parse_json)
    out["n_cast"] = cast.map(len)
    out["n_crew"] = crew.map(len)
    out["directors"] = crew.map(lambda c: [d.get("name") for d in c if d.get("job") == "Director"])
    out["director_ids"] = crew.map(lambda c: [d.get("id") for d in c if d.get("job") == "Director"])
    out["top_cast_ids"] = cast.map(
        lambda c: [d.get("id") for d in sorted(c, key=lambda d: d.get("order", 999))[:config.TOP_BILLED_CAST]]
    )
    out["crew_by_department"] = crew.map(lambda c: dict(Counter(d.get("department") for d in c)))
    out["n_spoken_languages"] = out["spoken_languages"].map(lambda v: len(parse_json(v)))
    out["imdb_num"] = pd.to_numeric(out["imdb_id"].str[2:], errors="coerce").astype("Int64")
    return out
