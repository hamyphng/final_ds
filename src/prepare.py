"""Step 1-2 (§4.4, §5): raw -> data/processed/films_{train,test}.parquet, cleaning_log.csv, inclusion_summary.csv.

Run as a module (`python -m src.prepare`) or call `build()` from notebooks/02_data_prepare.ipynb.
Manual inputs in data/manual/ are read, never written, except that new year-check flags are
*appended* to year_check.csv (existing rows are kept untouched).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import cleaning, config, cpi, features
from src.parsing import add_parsed_columns, load_raw

KEEP_COLUMNS = [  # identifiers and raw values kept next to the features (excluded fields are dropped, §4.4 rule 8)
    "id", "file", "imdb_id", "title", "original_language", "status",
    "year_raw", "year", "release_dt", "year_corrected", "in_window", "history_only",
    "runtime_raw", "budget_raw", "budget", "budget_2017", "log_budget_2017",
    "budget_missing", "budget_tiny", "credible_budget", "credits_missing",
    "genre_names", "country_codes", "director_ids", "top_cast_ids", "collection_id",
]
TRAIN_ONLY = ["revenue_raw", "revenue", "revenue_2017", "log_revenue", "revenue_tiny", "multiple_ok", "multiple"]


def read_manual() -> dict[str, pd.DataFrame]:
    def read(name, columns):
        path = config.MANUAL / name
        return pd.read_csv(path) if path.exists() else pd.DataFrame(columns=columns)
    return {
        "year_check": read("year_check.csv", cleaning.YEAR_CHECK_COLUMNS),
        "money_review": read("money_review.csv", cleaning.MONEY_REVIEW_COLUMNS),
        "company_aliases": read("company_aliases.csv", ["alias", "canonical", "n_films", "confirmed"]),
    }


def confirmed_aliases(aliases: pd.DataFrame) -> dict[str, str]:
    ok = aliases["confirmed"].astype(str).str.strip().str.lower().eq("yes")
    return dict(zip(aliases.loc[ok, "alias"], aliases.loc[ok, "canonical"]))


def clean_file(df: pd.DataFrame, file: str, manual: dict, cpi_table: pd.Series) -> tuple[pd.DataFrame, list[dict]]:
    """§4.4 rules 3-7 for one file. Returns the cleaned frame and its cleaning-log rows."""
    out, log = cleaning.apply_year_corrections(df, manual["year_check"], file)
    out["budget_raw"] = out["budget"]
    out["runtime_raw"] = out["runtime"]
    if "revenue" in out:
        out["revenue_raw"] = out["revenue"]
    out, money_log = cleaning.apply_money_fixes(out, manual["money_review"], file)
    out = cleaning.add_money_flags(out)

    out["in_window"] = out["year"].between(*config.YEAR_WINDOW).fillna(False).astype(int)
    out["history_only"] = (out["year"] < config.YEAR_WINDOW[0]).fillna(False).astype(int)
    out["credits_missing"] = ((out["n_cast"] == 0) & (out["n_crew"] == 0)).astype(int)

    out["budget_2017"] = cpi.to_2017_dollars(out["budget"].where(out["budget"] > 0), out["year"], cpi_table)
    out["log_budget_2017"] = np.log1p(out["budget_2017"])   # NaN when unknown; imputed per origin
    if "revenue" in out:
        out["revenue_2017"] = cpi.to_2017_dollars(out["revenue"], out["year"], cpi_table)
        out["log_revenue"] = np.log1p(out["revenue_2017"])   # model target y
        out["multiple"] = (out["revenue"] / out["budget"]).where(out["multiple_ok"] == 1)
    out["file"] = file
    return out, log + money_log


def add_features(df: pd.DataFrame, all_dates: pd.DataFrame, train_hist: pd.DataFrame,
                 aliases: dict[str, str]) -> tuple[pd.DataFrame, list[str]]:
    """Append all Step 2 feature groups. Feature columns replace raw columns of the same name."""
    parts = [
        features.timing_features(df),
        features.genre_features(df),
        features.origin_features(df),
        features.runtime_features(df),
        features.company_features(df, aliases),
        features.franchise_features(df, all_dates, train_hist),
        features.track_record_features(df, train_hist),
        features.extended_features(df),
        features.time_context_features(df, all_dates, train_hist),
    ]
    produced = [c for p in parts for c in p.columns]
    return pd.concat([df.drop(columns=[c for c in produced if c in df.columns])] + parts, axis=1), produced


def build(write: bool = True) -> dict[str, pd.DataFrame]:
    """Full Step 1-2 pipeline for both files."""
    cpi_table = cpi.annual_cpi()
    manual = read_manual()
    parsed = {f: add_parsed_columns(load_raw(f)) for f in ("train", "test")}

    cleaned, log = {}, []
    for f, d in parsed.items():
        cleaned[f], rows = clean_file(d, f, manual, cpi_table)
        log += rows

    # History sources: both files for outcome-free history (dates, genres, budgets, people);
    # train outcomes (incl. pre-window films) for everything that uses revenue
    all_dates = pd.concat([cleaned[f][["id", "release_dt", "collection_id", "director_ids", "genre_names",
                                       "credible_budget", "log_budget_2017", "budget_2017"]] for f in cleaned],
                          ignore_index=True)
    train_hist = cleaned["train"][["id", "release_dt", "collection_id", "director_ids", "top_cast_ids", "genre_names",
                                   "log_revenue", "multiple_ok", "multiple"]]
    aliases = confirmed_aliases(manual["company_aliases"])

    out = {}
    for f, d in cleaned.items():
        full, feature_cols = add_features(d, all_dates, train_hist, aliases)
        keep = KEEP_COLUMNS + (TRAIN_ONLY if f == "train" else [])
        out[f] = full[keep + feature_cols].reset_index(drop=True)

    out["cleaning_log"] = pd.DataFrame(log, columns=cleaning.LOG_COLUMNS)
    out["inclusion"] = inclusion_summary(out["train"], out["test"])
    if write:
        config.PROCESSED.mkdir(parents=True, exist_ok=True)
        for f in ("train", "test"):
            out[f].to_parquet(config.PROCESSED / f"films_{f}.parquet", index=False)
        out["cleaning_log"].to_csv(config.PROCESSED / "cleaning_log.csv", index=False)
        out["inclusion"].to_csv(config.PROCESSED / "inclusion_summary.csv")
    return out


def inclusion_summary(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Counts for every analysis subset (§4.4 rule 6)."""
    def counts(d):
        w = d["in_window"] == 1
        row = {
            "all films": len(d),
            "history only (before window)": int(d["history_only"].sum()),
            "in study window": int(w.sum()),
            "  budget unknown (0)": int((w & (d["budget_missing"] == 1)).sum()),
            "  budget tiny (< $10k)": int((w & (d["budget_tiny"] == 1)).sum()),
            "  credible budget (slate pool / planner)": int((w & (d["credible_budget"] == 1)).sum()),
            "  credits missing": int((w & (d["credits_missing"] == 1)).sum()),
            "  missing release date": int(d["release_dt"].isna().sum()),
        }
        if "multiple_ok" in d:
            row["  revenue tiny (< $10k)"] = int((w & (d["revenue_tiny"] == 1)).sum())
            row["  multiple / hit analysis (credible budget, revenue >= $10k)"] = int((w & (d["multiple_ok"] == 1)).sum())
        return row
    return pd.DataFrame({"train": counts(train), "test": counts(test)}).fillna(0).astype(int)


if __name__ == "__main__":
    res = build()
    print(res["inclusion"])
