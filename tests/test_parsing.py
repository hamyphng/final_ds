"""Step 1: date parsing and JSON-like column handling."""
import pandas as pd

from src.parsing import parse_json, parse_release_date


def test_two_digit_year_pivot():
    out = parse_release_date(pd.Series(["2/20/15", "7/1/18", "12/31/99", "1/1/00", "3/5/17"]))
    assert out.year_raw.tolist() == [2015, 1918, 1999, 2000, 2017]


def test_missing_date_is_na_not_error():
    out = parse_release_date(pd.Series(["5/1/10", None]))
    assert out.year_raw.isna().tolist() == [False, True]
    assert pd.isna(out.date_raw.iloc[1])


def test_parse_json_handles_missing_and_malformed():
    assert parse_json(float("nan")) == []
    assert parse_json("") == []
    assert parse_json("[{'id': 1, 'name': 'Drama'") == []
    assert parse_json("[{'id': 18, 'name': 'Drama'}]") == [{"id": 18, "name": "Drama"}]
