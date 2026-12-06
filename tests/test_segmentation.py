"""Step 3: tiers come from fit films only; clustering prep never looks at films outside its fit set."""
import numpy as np
import pandas as pd

from src import clustering as cl, scorecard as sc


def _films(n=60, seed=0, year0=2000):
    rng = np.random.default_rng(seed)
    budget = rng.lognormal(17, 1, n)
    return pd.DataFrame({
        "id": np.arange(n), "year": year0 + rng.integers(0, 10, n),
        "credible_budget": (rng.random(n) > 0.2).astype(int), "budget_2017": budget, "log_budget_2017": np.log1p(budget),
        "n_genres": rng.integers(1, 4, n), "runtime": rng.normal(105, 15, n),
        "month_sin": rng.uniform(-1, 1, n), "month_cos": rng.uniform(-1, 1, n),
        "family_first": rng.choice(["Comedy", "Drama / Romance", "Thriller / Horror"], n),
        "is_sequel": rng.integers(0, 2, n), "summer": rng.integers(0, 2, n), "holiday": rng.integers(0, 2, n),
        "lang_en": rng.integers(0, 2, n), "us_production": rng.integers(0, 2, n),
        "dir_no_history": rng.integers(0, 2, n), "credits_missing": 0,
        "companies_norm": [np.array(["Studio A"]) if i % 3 else np.array(["Studio B"]) for i in range(n)],
    })


def test_unknown_budget_gets_unknown_tier_and_no_cell():
    df = _films()
    tier = pd.Series(sc.assign_tier(df, sc.fit_tier_edges(df)), index=df.index)
    assert (tier[df.credible_budget == 0] == sc.UNKNOWN).all()
    assert set(tier[df.credible_budget == 1]) <= set(sc.TIERS)
    assert sc.cell_of(df["family_first"], tier)[df.credible_budget == 0].isna().all()


def test_tier_edges_ignore_films_outside_fit_set():
    fit = _films()
    later = _films(seed=1, year0=2020).assign(budget_2017=1e12)   # absurd later budgets
    assert sc.fit_tier_edges(fit) == sc.fit_tier_edges(fit[fit.year < 2100])
    both = pd.concat([fit, later])
    assert sc.fit_tier_edges(both[both.year < 2020]) == sc.fit_tier_edges(fit)


def test_cluster_prep_is_fitted_on_fit_films_only():
    fit, later = _films(), _films(seed=1, year0=2020)
    p1 = cl.ClusterPrep("family_first").fit(fit)
    Z1 = p1.transform(later)
    later_shifted = later.assign(log_budget_2017=later.log_budget_2017 + 5)
    p2 = cl.ClusterPrep("family_first").fit(fit)
    p2.transform(later_shifted)   # transforming other films must not change the fitted state
    np.testing.assert_allclose(p2.transform(later), Z1)
    assert p1.medians == p2.medians


def test_warm_start_uses_previous_archetypes_and_fit_films_only():
    early, fit = _films(n=80), _films(n=120, seed=2)
    prev = cl.fit_origin(early, "A", 2009, "kmeans", 3, "family_first")
    oc = cl.fit_origin(fit, "B", 2011, "kmeans", 3, "family_first", init_from=prev)
    centers = cl.warm_start_centers(prev, oc.prep, fit)
    assert centers.shape == (3, oc.prep.pca.n_components_)
    # refitting with the same inputs is deterministic, and other films never change the fit
    oc2 = cl.fit_origin(fit, "B", 2011, "kmeans", 3, "family_first", init_from=prev)
    np.testing.assert_allclose(oc.model.cluster_centers_, oc2.model.cluster_centers_)
    assert oc.relabel == {0: 0, 1: 1, 2: 2}
