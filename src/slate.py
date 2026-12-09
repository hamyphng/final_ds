"""Step 6 (§9.1-9.2): 0-1 knapsack with spend floor, genre / tentpole / optional segment caps (PuLP + CBC).

`solve_slate` is the single solver used by the retrospective replay and by the Slate Planner (Step 8).
Every film i has a cost B_i (2017 $) and a value v_i = s * R~_i - B_i, where R~_i is the strategy's
revenue forecast. The solver maximizes sum x_i v_i subject to

    floor * Budget <= sum x_i B_i <= Budget                  (floor = 0 for the flexible policy)
    sum_{i in family f} x_i B_i <= rho * Budget              for every family f   (rho = None: off)
    sum_{i in High tier} x_i <= h_max                                              (h_max = None: off)
    sum_{i in cluster c} x_i B_i <= rho_c * Budget           for every cluster c  (rho_c = None: off)
    x_i = 1 for locked films, x_i = 0 for excluded films

If the spend floor makes the problem infeasible, the floor drops to the largest feasible spend and
the result is flagged (`floor_relaxed`).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pulp

from src import config


@dataclass
class SlateResult:
    selected: np.ndarray                 # bool mask over the pool rows
    status: str                          # "optimal", "floor_relaxed" or "infeasible"
    spend: float = 0.0
    value: float = 0.0
    floor_used: float = 0.0
    notes: list = field(default_factory=list)


def _model(cost, value, family, tier, cluster, budget, floor_spend, rho, h_max, rho_c, lock, exclude, objective="value"):
    n = len(cost)
    prob = pulp.LpProblem("slate", pulp.LpMaximize)
    x = [pulp.LpVariable(f"x{i}", cat="Binary") for i in range(n)]
    if objective == "value":
        prob += pulp.lpSum(value[i] * x[i] for i in range(n))
    else:  # maximize spend (used to find the largest feasible floor)
        prob += pulp.lpSum(cost[i] * x[i] for i in range(n))
    prob += pulp.lpSum(cost[i] * x[i] for i in range(n)) <= budget
    if floor_spend > 0:
        prob += pulp.lpSum(cost[i] * x[i] for i in range(n)) >= floor_spend
    if rho is not None:
        for f in pd.unique(family):
            idx = np.flatnonzero(family == f)
            prob += pulp.lpSum(cost[i] * x[i] for i in idx) <= rho * budget
    if h_max is not None:
        idx = np.flatnonzero(tier == "High")
        if len(idx):
            prob += pulp.lpSum(x[i] for i in idx) <= h_max
    if rho_c is not None and cluster is not None:
        for c in pd.unique(cluster[~pd.isna(cluster)]):
            idx = np.flatnonzero(cluster == c)
            prob += pulp.lpSum(cost[i] * x[i] for i in idx) <= rho_c * budget
    for i in np.flatnonzero(lock):
        prob += x[i] == 1
    for i in np.flatnonzero(exclude):
        prob += x[i] == 0
    return prob, x


def _solve(prob, x):
    prob.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=20))
    status = pulp.LpStatus[prob.status]
    if status != "Optimal":
        return None
    return np.array([(v.value() or 0) > 0.5 for v in x])


def solve_slate(cost, value, family, tier, budget: float, *, cluster=None, floor: float = config.SPEND_FLOOR,
                rho: float | None = config.GENRE_CAP, h_max: int | None = config.TENTPOLE_CAP,
                rho_c: float | None = None, lock=None, exclude=None) -> SlateResult:
    """Solve one slate. Arrays are aligned with the pool rows; floor is a share of `budget` (0 = none)."""
    cost = np.asarray(cost, dtype=float)
    value = np.asarray(value, dtype=float)
    family = np.asarray(family, dtype=object)
    tier = np.asarray(tier, dtype=object)
    cluster = None if cluster is None else np.asarray(cluster, dtype=object)
    n = len(cost)
    lock = np.zeros(n, bool) if lock is None else np.asarray(lock, bool)
    exclude = np.zeros(n, bool) if exclude is None else np.asarray(exclude, bool)
    if n == 0:
        return SlateResult(np.zeros(0, bool), "infeasible", notes=["empty pool"])
    args = (cost, value, family, tier, cluster, budget)
    caps = dict(rho=rho, h_max=h_max, rho_c=rho_c, lock=lock, exclude=exclude)

    floor_spend = floor * budget
    sel = _solve(*_model(*args, floor_spend, **caps))
    status = "optimal"
    if sel is None and floor_spend > 0:
        best = _solve(*_model(*args, 0.0, objective="spend", **caps))
        if best is None:
            return SlateResult(np.zeros(n, bool), "infeasible", notes=["constraints (locks, caps) cannot all hold"])
        floor_spend = float(cost[best].sum()) * (1 - 1e-9)
        sel = _solve(*_model(*args, floor_spend, **caps))
        status = "floor_relaxed"
    if sel is None:
        return SlateResult(np.zeros(n, bool), "infeasible", notes=["constraints (locks, caps) cannot all hold"])
    return SlateResult(sel, status, float(cost[sel].sum()), float(value[sel].sum()), floor_spend)


def greedy_random_fill(cost, family, tier, budget: float, rng: np.random.Generator, *, floor: float = config.SPEND_FLOOR,
                       rho: float | None = config.GENRE_CAP, h_max: int | None = config.TENTPOLE_CAP,
                       max_tries: int = 50) -> np.ndarray | None:
    """S1 (§9.2): shuffle, walk the list, add a film while every constraint still holds; redraw if spend < floor."""
    cost = np.asarray(cost, dtype=float)
    family = np.asarray(family, dtype=object)
    tier = np.asarray(tier, dtype=object)
    for _ in range(max_tries):
        order = rng.permutation(len(cost))
        sel = np.zeros(len(cost), bool)
        spend, fam_spend, n_high = 0.0, {}, 0
        for i in order:
            c = cost[i]
            if spend + c > budget:
                continue
            if rho is not None and fam_spend.get(family[i], 0.0) + c > rho * budget:
                continue
            if h_max is not None and tier[i] == "High" and n_high + 1 > h_max:
                continue
            sel[i] = True
            spend += c
            fam_spend[family[i]] = fam_spend.get(family[i], 0.0) + c
            n_high += tier[i] == "High"
        if spend >= floor * budget:
            return sel
    return None


def risk_weighted_revenue(r_mean, r_q25, w: float) -> np.ndarray:
    """§10.2: R~ = (1 - w) * R_med + w * R_q25 (w = 0 aggressive / S4, w = 1 conservative / S5)."""
    return (1 - w) * np.asarray(r_mean, dtype=float) + w * np.asarray(r_q25, dtype=float)
