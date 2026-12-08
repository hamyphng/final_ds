"""Time-context features: rolling windows end >= 28 days before the film and never use its own outcome."""
import numpy as np
import pandas as pd

from src import config, features

D = pd.Timestamp


def _films():
    # five Comedy films and one Drama film; ids 1-6
    return pd.DataFrame({
        "id": [1, 2, 3, 4, 5, 6],
        "release_dt": [D("2010-01-01"), D("2010-03-01"), D("2010-03-20"), D("2010-04-01"), D("2014-01-01"), D("2010-04-05")],
        "genre_names": [["Comedy"]] * 5 + [["Drama"]],
        "collection_id": [1, pd.NA, pd.NA, 1, 1, pd.NA],
        "director_ids": [[7], [8], [8], [7], [9], [7]],
        "credible_budget": [1, 1, 1, 1, 1, 0],
        "budget_2017": [150e6, 10e6, 20e6, 30e6, 40e6, np.nan],
        "log_budget_2017": np.log1p([150e6, 10e6, 20e6, 30e6, 40e6, np.nan]),
        "log_revenue": [10.0, 12.0, 14.0, 16.0, 99.0, 11.0],
        "multiple_ok": [1, 1, 1, 1, 1, 0],
        "multiple": [3.0, 1.0, 1.0, 1.0, 50.0, np.nan],
    })


def _features():
    f = _films()
    return f, features.time_context_features(f, f, f)


def test_market_window_excludes_recent_and_own_outcomes():
    f, t = _features()
    # film 4 (2010-04-01): films 1 and 2 are >= 28 days earlier; film 3 (12 days) and itself are not
    assert t.loc[3, "mkt_n_3y"] == 2
    assert t.loc[3, "mkt_mean_logrev_3y"] == 11.0
    assert t.loc[3, "mkt_hit_rate_3y"] == 0.5
    # the first film has no history; the 99 outlier (2014) never reaches earlier films
    assert t.loc[0, "mkt_n_3y"] == 0 and np.isnan(t.loc[0, "mkt_mean_logrev_3y"])
    assert t.loc[:3, "mkt_mean_logrev_3y"].max() < 99


def test_lookback_drops_films_older_than_three_years():
    f, t = _features()
    # film 5 (2014-01-01): everything from 2010 is older than 3 x 365 days
    assert t.loc[4, "mkt_n_3y"] == 0


def test_genre_rate_is_shrunk_toward_market():
    f, t = _features()
    # film 6 (Drama, 2010-04-05): market = films 1, 2 (mean 11); no Drama history -> relative = 0
    assert t.loc[5, "fam_n_3y"] == 0 and t.loc[5, "fam_rel_logrev_3y"] == 0.0
    # film 4 (Comedy): both market films are Comedy -> family mean equals market mean
    assert abs(t.loc[3, "fam_rel_logrev_3y"]) < 1e-12


def test_crowding_excludes_the_film_itself():
    f, t = _features()
    # film 4 (2010-04-01): within +/- 14 days are film 3 (Mar 20) and film 6 (Apr 5)
    assert t.loc[3, "comp_n_pm14d"] == 2
    assert t.loc[3, "comp_same_family_pm14d"] == 1
    # film 1 is the only big-budget film and has no neighbours
    assert t.loc[0, "comp_n_pm14d"] == 0 and t.loc[0, "comp_big_pm14d"] == 0


def test_budget_relative_uses_earlier_films_and_skips_unknown_budgets():
    f, t = _features()
    # film 3 (Mar 20): earlier credible budgets are films 1 and 2
    expected = f.loc[2, "log_budget_2017"] - f.loc[[0, 1], "log_budget_2017"].mean()
    assert np.isclose(t.loc[2, "budget_rel_3y"], expected)
    assert np.isnan(t.loc[5, "budget_rel_3y"])          # non-credible budget


def test_recency_uses_previous_film_only():
    f, t = _features()
    # film 4: previous collection film is film 1 (90 days earlier), outcome 10
    assert np.isclose(t.loc[3, "coll_years_since_prev"], 90 / 365.25)
    assert t.loc[3, "coll_prev_logrev"] == 10.0
    assert np.isnan(t.loc[0, "coll_years_since_prev"])
    # film 6 (director 7, Apr 5): film 4 is only 4 days earlier -> previous counted film is film 1
    assert np.isclose(t.loc[5, "dir_years_since_last"], 94 / 365.25)
    assert config.HISTORY_GAP_DAYS == 28
