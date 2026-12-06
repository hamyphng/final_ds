"""Step 4 (§7.4): Mondrian split conformal by budget tier.

* Groups: Low / Mid / High / Unknown budget (origin tiers). A group with fewer than
  MIN_CONFORMAL_TIER_N calibration films uses the pooled residuals.
* Quantile q_tau = the ceil((n+1) tau)-th order statistic of the group's calibration residuals
  (r = y - yhat), clipped to [1, n].
* 80% interval: [yhat + q_0.10, yhat + q_0.90]; 75% lower bound: yhat + q_0.25.
* P(M >= m) = share of calibration residuals r_j with exp(yhat + r_j) - 1 >= m * B (credible budgets only).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src import config

LEVELS = {"lo": (1 - config.INTERVAL_LEVEL) / 2, "hi": 1 - (1 - config.INTERVAL_LEVEL) / 2, "q25": config.LOWER_BOUND_Q}


def order_stat_quantile(r: np.ndarray, tau: float) -> float:
    r = np.sort(np.asarray(r))
    n = len(r)
    k = min(max(math.ceil((n + 1) * tau), 1), n)
    return float(r[k - 1])


class MondrianConformal:
    def fit(self, groups: pd.Series, residuals: np.ndarray) -> "MondrianConformal":
        g = pd.Series(np.asarray(groups, dtype=object))
        r = np.asarray(residuals)
        self.pooled = r
        self.residuals = {}
        self.source = {}
        for grp in g.unique():
            rr = r[(g == grp).to_numpy()]
            if len(rr) >= config.MIN_CONFORMAL_TIER_N:
                self.residuals[grp], self.source[grp] = rr, "tier"
        self.q = {grp: {k: order_stat_quantile(rr, t) for k, t in LEVELS.items()} for grp, rr in self.residuals.items()}
        self.q_pooled = {k: order_stat_quantile(r, t) for k, t in LEVELS.items()}
        self.n = g.value_counts().to_dict()
        return self

    def _res(self, grp):
        return self.residuals.get(grp, self.pooled)

    def quantiles(self, groups: pd.Series) -> pd.DataFrame:
        rows = [self.q.get(g, self.q_pooled) for g in np.asarray(groups, dtype=object)]
        return pd.DataFrame(rows, index=getattr(groups, "index", None))

    def p_multiple(self, yhat: np.ndarray, budget: np.ndarray, groups: pd.Series, m: float) -> np.ndarray:
        """Empirical P(M >= m) from the group's calibration residuals; NaN without a budget."""
        out = np.full(len(yhat), np.nan)
        for i, (yh, b, g) in enumerate(zip(yhat, budget, np.asarray(groups, dtype=object))):
            if pd.notna(b) and b > 0:
                out[i] = float(np.mean(np.exp(yh + self._res(g)) - 1 >= m * b))
        return out

    def table(self) -> pd.DataFrame:
        rows = []
        for g in list(self.n):
            q = self.q.get(g, self.q_pooled)
            rows.append({"group": g, "n_calib": self.n[g], "residuals": self.source.get(g, "pooled"), **q})
        return pd.DataFrame(rows).set_index("group")
