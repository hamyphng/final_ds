# External data sources

| File | Series | Source | Retrieved |
|---|---|---|---|
| `CPIAUCNS_monthly.csv` | CPI-U, U.S. city average, all items, **not seasonally adjusted**, monthly, 1982–84 = 100 | FRED (St. Louis Fed), series `CPIAUCNS`; https://fred.stlouisfed.org/series/CPIAUCNS. The same index as BLS `CUUR0000SA0` | 2026-12-06 |

Annual averages are the mean of the 12 monthly values, which is how BLS defines the CUUR0000SA0 annual average. `src/cpi.py` computes them and checks 2017 = 245.120 and 1990 = 130.7 against the published BLS annual averages.

Use (§4.2): a **common-dollar adjustment** to 2017 US dollars, $X^{2017} = X \cdot CPI_{2017} / CPI_{year}$. It is not a precise deflator for worldwide grosses or production costs.
