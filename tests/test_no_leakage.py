"""Step 2 (§5.2): no history feature may use a film released < 28 days before, or after, the film it describes."""
import pandas as pd

from src import features

D = pd.Timestamp


def _films():
    # person 7 directs four films; collection 1 has three films
    return pd.DataFrame({
        "id": [1, 2, 3, 4],
        "release_dt": [D("2010-01-01"), D("2010-01-29"), D("2010-02-20"), D("2011-06-01")],
        "director_ids": [[7], [7], [7], [7]],
        "top_cast_ids": [[], [], [], []],
        "collection_id": [1, 1, pd.NA, 1],
        "log_revenue": [10.0, 12.0, 14.0, 99.0],
    })


def test_gap_is_at_least_28_days_and_excludes_later_films():
    f = _films()
    t = features.track_record_features(f, f)
    # film 2 is exactly 28 days after film 1 -> film 1 counts
    assert t.loc[1, "dir_prior_films"] == 1 and t.loc[1, "dir_prior_mean_logrev"] == 10.0
    # film 3 is 22 days after film 2 -> only film 1 counts (film 2 is too recent)
    assert t.loc[2, "dir_prior_films"] == 1 and t.loc[2, "dir_prior_max_logrev"] == 10.0
    # the first film has no history, and the later film 4 (log_revenue 99) never leaks backwards
    assert t.loc[0, "dir_prior_films"] == 0 and t.loc[0, "dir_no_history"] == 1
    assert t["dir_prior_max_logrev"].max() < 99.0


def test_film_never_counts_as_its_own_history():
    f = _films()
    st = features.prior_stats(f[["id", "release_dt", "collection_id"]], f, "collection_id",
                              value="log_revenue", gap=pd.Timedelta(days=0))
    assert 1 not in st.index                  # its only same-day match is itself -> no history
    assert st.loc[2, "n_prior"] == 1          # film 1
    assert st.loc[4, "n_prior"] == 2          # films 1 and 2 only


def test_sequel_flag_needs_an_earlier_film_in_collection():
    f = _films()
    fr = features.franchise_features(f, f[["id", "release_dt", "collection_id"]], f)
    assert fr["is_sequel"].tolist() == [0, 1, 0, 1]
    assert fr.loc[3, "collection_prior_mean_logrev"] == 11.0


def test_missing_credits_are_not_no_history():
    f = _films()
    f.loc[3, "director_ids"] = []
    t = features.track_record_features(f, f)
    assert pd.isna(t.loc[3, "dir_prior_films"]) and t.loc[3, "dir_no_history"] == 0
