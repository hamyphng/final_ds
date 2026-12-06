"""Step 1 (§4.2): convert money to 2017 US dollars with annual-average CPI-U from data/external/."""
from __future__ import annotations

import pandas as pd

from src import config

CPI_FILE = config.EXTERNAL / "CPIAUCNS_monthly.csv"
# Published BLS annual averages (CUUR0000SA0), used as a check on the file.
_CHECKS = {2017: 245.120, 1990: 130.7}


def annual_cpi() -> pd.Series:
    """Annual-average CPI-U by year (mean of the 12 monthly NSA values; complete years only)."""
    m = pd.read_csv(CPI_FILE, parse_dates=["observation_date"])
    m["year"] = m.observation_date.dt.year
    g = m.groupby("year").CPIAUCNS
    annual = g.mean()[g.count() == 12].round(3)
    for year, value in _CHECKS.items():
        assert abs(annual[year] - value) < 0.051, f"CPI {year} = {annual[year]}, expected {value}"
    return annual


def to_2017_dollars(amount: pd.Series, year: pd.Series, cpi: pd.Series | None = None) -> pd.Series:
    """X * CPI_2017 / CPI_year. Missing year -> missing result."""
    cpi = annual_cpi() if cpi is None else cpi
    factor = cpi[config.BASE_CPI_YEAR] / year.astype("float").map(cpi)
    return amount * factor
