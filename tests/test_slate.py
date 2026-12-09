"""Step 6 solver and Step 8 planner logic (src/slate.py, src/planner.py) on tiny hand-made pools."""
import numpy as np
import pandas as pd

from src import planner as pl
from src.slate import greedy_random_fill, solve_slate


def pool():
    return pd.DataFrame({
        "budget": [50.0, 40.0, 30.0, 20.0, 10.0],
        "R_med": [200.0, 60.0, 90.0, 10.0, 40.0],
        "R_q25": [80.0, 30.0, 50.0, 5.0, 25.0],
        "family": ["A", "A", "B", "B", "C"],
        "tier": ["High", "High", "Mid", "Low", "Low"],
        "cluster": [0, 0, 1, 1, 2],
        "p_breakeven": [0.7, 0.3, 0.6, 0.1, 0.8],
    })


def test_budget_floor_and_caps_hold():
    p = pool()
    v = 0.5 * p.R_med - p.budget
    r = solve_slate(p.budget, v, p.family, p.tier, budget=100, floor=0.9, rho=0.6, h_max=1)
    spend = p.budget[r.selected].sum()
    assert 90 <= spend <= 100
    assert (p.tier[r.selected] == "High").sum() <= 1
    assert p[r.selected].groupby("family").budget.sum().max() <= 60


def test_lock_and_exclude():
    p = pool()
    v = 0.5 * p.R_med - p.budget
    lock = np.array([0, 0, 0, 1, 0], bool)
    excl = np.array([1, 0, 0, 0, 0], bool)
    r = solve_slate(p.budget, v, p.family, p.tier, budget=100, floor=0, lock=lock, exclude=excl)
    assert r.selected[3] and not r.selected[0]


def test_floor_relaxed_when_infeasible():
    p = pool()
    r = solve_slate(p.budget, -p.budget, p.family, p.tier, budget=1000, floor=0.9, rho=None, h_max=None)
    assert r.status == "floor_relaxed" and r.selected.all()


def test_flexible_drops_negative_films_and_no_go():
    p = pool()
    flex = pl.plan(p, pl.PlanInputs(budget=100, w=0, s=0.5, rho=None, h_max=None, policy="flexible"))
    assert not flex.slate.selected[[1, 3]].any()          # negative expected profit
    strict = pl.plan(p, pl.PlanInputs(budget=100, w=1, s=0.5, rho=None, h_max=None, policy="no_go_allowed", p_min=0.95))
    assert strict.no_go


def test_greedy_fill_respects_constraints():
    p = pool()
    sel = greedy_random_fill(p.budget, p.family, p.tier, 100, np.random.default_rng(0), floor=0.5, rho=0.6, h_max=1)
    assert sel is not None and p.budget[sel].sum() <= 100 and (p.tier[sel] == "High").sum() <= 1


def test_origin_for_year_and_p_multiple():
    assert pl.origin_for_year(2009) is None and pl.origin_for_year(2011) == "A" and pl.origin_for_year(2017) == "D"
    assert pl.origin_for_year(2019) == "E"
    res = {"Low": np.zeros(40), "pooled": np.zeros(40)}
    p = pl.p_multiple([np.log1p(300.0)], [100.0], ["Low"], res, 2.0)
    assert p[0] == 1.0


def test_median_revenue_uses_tier_median_and_pooled_fallback():
    big = np.linspace(-1.0, 3.0, 41)                  # 41 residuals, median 1.0
    res = {"High": big, "Low": np.array([5.0]), "pooled": np.zeros(41)}
    out = pl.median_revenue([10.0, 10.0], ["High", "Low"], res)
    assert np.isclose(out[0], np.expm1(11.0))           # tier median used
    assert np.isclose(out[1], np.expm1(10.0))           # thin tier -> pooled median (0)
