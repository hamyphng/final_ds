"""Cleaning rules and cleaning log: duplicates, two-digit-year cross-check, zero/tiny budgets (Step 1, §4.4)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config

YEAR_CHECK_COLUMNS = [
    "file", "id", "imdb_id", "title", "release_date", "year_raw", "flags",
    "imdb_url", "confirmed_year", "note",
]
MONEY_REVIEW_COLUMNS = [
    "file", "id", "imdb_id", "title", "year", "field", "value", "suggested_value",
    "imdb_url", "corrected_value", "note",
]
LOG_COLUMNS = ["file", "id", "field", "old", "new", "rule", "source"]


# ---------------------------------------------------------------------------
# Rule 3: two-digit years
# ---------------------------------------------------------------------------
def year_check_flags(df: pd.DataFrame, file: str) -> pd.DataFrame:
    """Films parsed as 2000-2017 that may really be 1900-1917 (§4.4 rule 3).

    Flags: imdb id below IMDB_OLD_ID_FLAG, no cast and no crew, runtime under 40 min.
    The CPI-based budget flag is added by `cpi_budget_flags` once CPI is loaded.
    `confirmed_year` and `note` are left blank for the manual IMDb lookup.
    """
    recent = df["year_raw"].between(2000, 2017)
    rules = {
        "imdb_id<100000": df["imdb_num"] < config.IMDB_OLD_ID_FLAG,
        "no_cast_crew": (df["n_cast"] == 0) & (df["n_crew"] == 0),
        "runtime<40": df["runtime"] < 40,
    }
    hit = pd.DataFrame({k: (v & recent).fillna(False) for k, v in rules.items()})
    return _year_sheet(df.loc[hit.any(axis=1)], file,
                       hit.loc[hit.any(axis=1)].apply(lambda r: ";".join(r.index[r]), axis=1))


def cpi_budget_flags(df: pd.DataFrame, file: str, floor_2017: float) -> pd.DataFrame:
    """Plausibility flag 'cpi_budget': parsed 2000-2017 with a credible budget below `floor_2017` (2017 $).

    A 1910s budget read as 2010s looks implausibly small for its parsed year.
    """
    m = df["year_raw"].between(2000, 2017) & (df["budget"] >= config.TINY_MONEY) & (df["budget_2017_raw"] < floor_2017)
    return _year_sheet(df.loc[m], file, pd.Series("cpi_budget", index=df.index[m]))


def _year_sheet(rows: pd.DataFrame, file: str, flags: pd.Series) -> pd.DataFrame:
    out = rows.copy()
    out["flags"] = flags
    out["file"] = file
    out["imdb_url"] = "https://www.imdb.com/title/" + out["imdb_id"]
    out["confirmed_year"] = np.nan
    out["note"] = ""
    return out[YEAR_CHECK_COLUMNS]


def apply_year_corrections(df: pd.DataFrame, year_check: pd.DataFrame, file: str) -> tuple[pd.DataFrame, list[dict]]:
    """Set `year` / `release_dt` from confirmed manual years. Unconfirmed rows keep the parsed year."""
    out = df.copy()
    out["year"] = out["year_raw"]
    out["release_dt"] = out["date_raw"]
    out["year_corrected"] = False
    sheet = year_check[year_check["file"] == file]
    confirmed = pd.to_numeric(sheet["confirmed_year"], errors="coerce")
    log = []
    for film_id, new_year in zip(sheet["id"][confirmed.notna()], confirmed.dropna().astype(int)):
        i = out.index[out["id"] == film_id][0]
        old_year = int(out.at[i, "year_raw"])
        if new_year == old_year:
            continue
        out.at[i, "year"] = new_year
        out.at[i, "release_dt"] = out.at[i, "date_raw"].replace(year=new_year)
        out.at[i, "year_corrected"] = True
        log.append(dict(file=file, id=film_id, field="year", old=old_year, new=new_year,
                        rule="4.4-3 two-digit year", source="data/manual/year_check.csv"))
    return out, log


# ---------------------------------------------------------------------------
# Rules 4-5: zero and tiny money values
# ---------------------------------------------------------------------------
def money_review_sheet(df: pd.DataFrame, file: str) -> pd.DataFrame:
    """Budgets (and train revenues) with 0 < value < TINY_MONEY, for manual review (§4.4 rule 5).

    `suggested_value` is value x 1,000,000 when value < 1,000 (a figure plausibly recorded in
    millions). It is only a hint: a value is changed only if `corrected_value` is filled in.
    """
    rows = []
    for field in ("budget", "revenue"):
        if field not in df:
            continue
        m = (df[field] > 0) & (df[field] < config.TINY_MONEY)
        part = df.loc[m, ["id", "imdb_id", "title", "year_raw", field]].rename(
            columns={"year_raw": "year", field: "value"})
        part["field"] = field
        rows.append(part)
    out = pd.concat(rows, ignore_index=True)
    out["file"] = file
    out["suggested_value"] = np.where(out["value"] < 1_000, out["value"] * 1_000_000, np.nan)
    out["imdb_url"] = "https://www.imdb.com/title/" + out["imdb_id"]
    out["corrected_value"] = np.nan
    out["note"] = ""
    return out[MONEY_REVIEW_COLUMNS]


def apply_money_fixes(df: pd.DataFrame, review: pd.DataFrame, file: str) -> tuple[pd.DataFrame, list[dict]]:
    out = df.copy()
    sheet = review[review["file"] == file]
    fixed = pd.to_numeric(sheet["corrected_value"], errors="coerce")
    log = []
    for (_, row), new in zip(sheet[fixed.notna()].iterrows(), fixed.dropna()):
        i = out.index[out["id"] == row["id"]][0]
        old = out.at[i, row["field"]]
        if new == old:
            continue
        out.at[i, row["field"]] = new
        log.append(dict(file=file, id=row["id"], field=row["field"], old=old, new=new,
                        rule="4.4-5 tiny money value", source="data/manual/money_review.csv"))
    return out, log


def add_money_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Rules 4-5 flags. Budget 0 = unknown; < TINY_MONEY = not credible for multiples."""
    out = df.copy()
    out["budget_missing"] = (out["budget"] == 0).astype(int)
    out["budget_tiny"] = ((out["budget"] > 0) & (out["budget"] < config.TINY_MONEY)).astype(int)
    out["credible_budget"] = (out["budget"] >= config.TINY_MONEY).astype(int)
    if "revenue" in out:
        out["revenue_tiny"] = (out["revenue"] < config.TINY_MONEY).astype(int)
        out["multiple_ok"] = ((out["credible_budget"] == 1) & (out["revenue_tiny"] == 0)).astype(int)
    return out
