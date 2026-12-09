"""Build the per-film data the dashboard needs (app/data/), from the outputs of the notebook pipeline.

    python run_pipeline.py          # first: notebooks 01-08 (needs data/raw/train.csv, test.csv from Kaggle)
    python app/build_data.py        # then: writes app/data/*.parquet, meta.json and app/app_data.zip

Reads only frozen outputs and never refits a forecasting model:
  data/processed/films_{train,test}.parquet     (02_data_prepare)
  artifacts/results/step4_predictions.parquet  (06_models: calibration + evaluation forecasts per origin)
  artifacts/origins/{A..E}/                      (models.joblib, tier_edges.json, cluster_assignments, archetypes)

Writes:
  contrib.parquet      exact TreeSHAP contributions (log scale) of every candidate, for the waterfall chart
  candidates.parquet   test.csv candidates 2010-2017 with a credible budget, each scored by its own origin
                       model (§11.1): calibrated median forecast, 80% interval, 75% lower bound, P(M >= 2), top SHAP drivers
  residuals.parquet    LightGBM calibration residuals per origin and tier (live P(M >= 1/s) for any s)
  train_films.parquet  light per-film table of train.csv (market trends, "similar films")
  replay.parquet       retrospective slate ranking per block and strategy (Step 6 preview, §9)
  ranking.parquet      precision@k, NDCG@k, Spearman per block and strategy
  reliability.parquet  reliability diagram of P(M >= 2), pooled over blocks
  meta.json            build time, counts, settings
"""
from __future__ import annotations

import json
import sys
import time
import warnings
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from src import config, evaluate as ev, planner as pl, scorecard as sc  # noqa: E402
from src.conformal import MondrianConformal  # noqa: E402
from src.slate import greedy_random_fill, risk_weighted_revenue, solve_slate  # noqa: E402

warnings.filterwarnings("ignore")
OUT = ROOT / "app" / "data"
ORIGIN_DIR = config.ARTIFACTS / "origins"
MAIN = "lgbm"
N_RANDOM = 200          # S1 draws per block (plan: 1,000 in the Step 6 notebook)
N_PERM = 200            # permutation re-solves per block for S4 (plan: 1,000)


def family_column() -> str:
    p = config.ARTIFACTS / "protocol" / "step1_protocol.json"
    proto = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    return "family_priority" if proto.get("primary_genre_rule") == "priority_order" else "family_first"


def edges_of(o: str) -> tuple[float, float]:
    t = json.loads((ORIGIN_DIR / o / "tier_edges.json").read_text(encoding="utf-8"))
    return t["low_mid"], t["mid_high"]


def archetype_names(o: str) -> dict:
    a = pd.read_csv(ORIGIN_DIR / o / "archetypes.csv")
    return dict(zip(a["cluster"], a["name"]))


def top_drivers(contrib: pd.DataFrame, k: int = 3) -> list[str]:
    c = contrib.drop(columns="base_value")
    out = []
    for _, row in c.iterrows():
        top = row.reindex(row.abs().sort_values(ascending=False).index[:k])
        out.append("; ".join(f"{f} {v:+.2f}" for f, v in top.items()))
    return out


# ---------------------------------------------------------------------------
def build_residuals(pred: pd.DataFrame, model: str = MAIN) -> pd.DataFrame:
    c = pred[(pred.model == model) & (pred.set == "calib")]
    return pd.DataFrame({"origin": c.origin, "tier": c.tier.astype(str), "r": c.y - c.yhat}).reset_index(drop=True)


def residual_sets(pred: pd.DataFrame, model: str, origin: str) -> dict[str, np.ndarray]:
    r = build_residuals(pred, model)
    r = r[r.origin == origin]
    return {t: g["r"].to_numpy() for t, g in r.groupby("tier")} | {"pooled": r["r"].to_numpy()}


def build_candidates(test: pd.DataFrame, train: pd.DataFrame, resid: pd.DataFrame, family: str):
    w = test[test.in_window == 1].copy()
    w["origin"] = w["year"].map(lambda y: pl.origin_for_year(int(y)) if pd.notna(y) else None)
    counts = {"test_in_window": int(len(w)),
              "excluded_before_2010": int((w["year"] < 2010).sum()),
              "excluded_no_credible_budget": int(((w["year"] >= 2010) & (w["credible_budget"] != 1)).sum())}
    w = w[w["origin"].isin(list(pl.BLOCKS)) & (w["credible_budget"] == 1)]
    parts, contribs = [], []
    for o, d in w.groupby("origin"):
        models = joblib.load(ORIGIN_DIR / o / "models.joblib")
        m = models[MAIN]
        conf = pd.read_csv(ORIGIN_DIR / o / "conformal.csv")
        smear = float(conf.loc[conf.model == MAIN, "smear"].iloc[0])
        r = resid[resid.origin == o]
        cp = MondrianConformal().fit(r["tier"], r["r"].to_numpy())
        edges = edges_of(o)
        tier = pl.tier_of(d, edges)
        yhat, contrib = pl.score_lgbm(m, d)
        q = cp.quantiles(pd.Series(tier, index=d.index))
        ca = pd.read_parquet(ORIGIN_DIR / o / "cluster_assignments.parquet")
        ca = ca[ca.file == "test"].set_index("id")["cluster"]
        names = archetype_names(o)
        out = pd.DataFrame({
            "id": d["id"].to_numpy(), "title": d["title"].to_numpy(), "year": d["year"].to_numpy(),
            "release_dt": d["release_dt"].to_numpy(), "origin": o, "block": pl.BLOCK_LABEL[o],
            "family": d[family].astype(str).to_numpy(), "tier": tier, "is_sequel": d["is_sequel"].to_numpy(),
            "budget": d["budget_2017"].to_numpy(), "yhat": yhat, "smear": smear,
            "lo": yhat + q["lo"].to_numpy(), "hi": yhat + q["hi"].to_numpy(), "lb25": yhat + q["q25"].to_numpy(),
        })
        out["cluster"] = out["id"].map(ca)
        out["archetype"] = out["cluster"].map(names)
        res = {t: g["r"].to_numpy() for t, g in r.groupby("tier")} | {"pooled": r["r"].to_numpy()}
        out["R_med"] = pl.median_revenue(out.yhat, out.tier, res)   # calibrated median, no Duan smearing
        out["R_q25"] = np.exp(out.lb25) - 1
        out["R_lo"], out["R_hi"] = np.exp(out.lo) - 1, np.exp(out.hi) - 1
        out["p_hit"] = pl.p_multiple(out.yhat, out.budget, out.tier, res, config.HIT_MULTIPLE)
        out["drivers"] = top_drivers(contrib.set_axis(out.index))
        parts.append(out)
        contribs.append(contrib.reset_index(drop=True).assign(id=d["id"].to_numpy(), origin=o))
    cand = pd.concat(parts, ignore_index=True).sort_values(["origin", "R_med"], ascending=[True, False])
    counts["candidates"] = cand.groupby("block").size().to_dict()
    return cand, pd.concat(contribs, ignore_index=True), counts


def build_train_films(train: pd.DataFrame, family: str) -> pd.DataFrame:
    cols = ["id", "title", "year", family, "credible_budget", "budget_2017", "revenue_2017", "multiple", "multiple_ok",
            "is_sequel", "lang_en", "in_window"]
    t = train[cols].rename(columns={family: "family"}).copy()
    for o in list(pl.BLOCKS) + [pl.FORWARD]:
        ca = pd.read_parquet(ORIGIN_DIR / o / "cluster_assignments.parquet")
        ca = ca[ca.file == "train"].set_index("id")["cluster"]
        t[f"cluster_{o}"] = t["id"].map(ca)
    return t


# ---------------------------------------------------------------------------
# Retrospective slate ranking (Step 6 preview)
# ---------------------------------------------------------------------------
def cell_multiple(o: str, fam: pd.Series, tier: pd.Series) -> np.ndarray:
    """S2: fit-years median multiple of the film's family x tier cell (tier fallback for thin cells and Other)."""
    card = pd.read_csv(ORIGIN_DIR / o / "scorecard_cells.csv", index_col=0)
    cells = card[card.level == "cell"]
    tiers = card[card.level == "tier"]
    out = []
    for f, t in zip(fam, tier):
        key = f"{f} · {t}"
        if key in cells.index and not bool(cells.loc[key, "thin"]):
            out.append(cells.loc[key, "median_multiple"])
        else:
            out.append(tiers.loc[t, "median_multiple"])
    return np.array(out, dtype=float)


def ndcg_at_k(score: np.ndarray, gain: np.ndarray, k: int) -> float:
    order = np.argsort(-score)[:k]
    ideal = np.sort(gain)[::-1][:k]
    disc = 1 / np.log2(np.arange(2, k + 2))
    return float((gain[order] * disc[:len(order)]).sum() / (ideal * disc[:len(ideal)]).sum())


def replay(pred: pd.DataFrame, s: float = config.STUDIO_SHARE) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(config.RANDOM_STATE)
    rows, rank_rows = [], []
    for o in pl.BLOCKS:
        e = pred[(pred.origin == o) & (pred.set == "eval") & (pred.credible == 1)]
        base = e[e.model == MAIN].set_index("id")
        bo = e[e.model == "budget_only"].set_index("id").reindex(base.index)
        B = base["budget"].to_numpy()
        R = base["revenue"].to_numpy()
        budget = config.BUDGET_SHARE * B.sum()
        realized = s * R - B
        fam, tier = base["family"].to_numpy(), base["tier"].astype(str).to_numpy()
        med = pl.median_revenue(base["yhat"], tier, residual_sets(pred, MAIN, o))   # calibrated median (no smearing)
        forecasts = {
            "S0 Hindsight oracle": R,
            "S2 Historical cell": cell_multiple(o, base["family"], base["tier"].astype(str)) * B,
            "S3 Budget-only": pl.median_revenue(bo["yhat"], bo["tier"].astype(str), residual_sets(pred, "budget_only", o)),
            "S4 Main model": med,
            "S5 Main, conservative": base["R_q25"].to_numpy(),
        }
        forecasts["Balanced (w = 0.5)"] = risk_weighted_revenue(med, base["R_q25"],
                                                                config.RISK_STANCES["balanced"]["w"])
        block = pl.BLOCK_LABEL[o]

        def add(name, sel, extra=None):
            rows.append({"block": block, "strategy": name, "n_pool": len(B), "budget": budget, "n_films": int(sel.sum()),
                         "spend": float(B[sel].sum()), "profit": float(realized[sel].sum()),
                         "profit_winsor": float(np.clip(realized, *np.percentile(realized, [1, 99]))[sel].sum()),
                         "hit_rate": float((R[sel] / B[sel] >= config.HIT_MULTIPLE).mean()) if sel.any() else np.nan,
                         "multiple": float(R[sel].sum() / B[sel].sum()) if sel.any() else np.nan,
                         "worst_film": float(realized[sel].min()) if sel.any() else np.nan, **(extra or {})})

        for name, f in forecasts.items():
            st = config.RISK_STANCES["balanced"] if name.startswith("Balanced") else {"rho": config.GENRE_CAP, "h_max": config.TENTPOLE_CAP}
            r = solve_slate(B, s * f - B, fam, tier, budget, rho=st["rho"], h_max=st["h_max"])
            add(name, r.selected, {"status": r.status})
        for name in ("aggressive", "conservative"):
            st = config.RISK_STANCES[name]
            f = risk_weighted_revenue(med, base["R_q25"], st["w"])
            r = solve_slate(B, s * f - B, fam, tier, budget, rho=st["rho"], h_max=st["h_max"])
            add(f"{name.capitalize()} (w = {st['w']:g})", r.selected, {"status": r.status})

        draws = [greedy_random_fill(B, fam, tier, budget, rng) for _ in range(N_RANDOM)]
        draws = [d for d in draws if d is not None]
        prof = np.array([realized[d].sum() for d in draws])
        rows.append({"block": block, "strategy": "S1 Random", "n_pool": len(B), "budget": budget,
                     "n_films": float(np.mean([d.sum() for d in draws])), "spend": float(np.mean([B[d].sum() for d in draws])),
                     "profit": float(prof.mean()), "profit_winsor": np.nan,
                     "hit_rate": float(np.mean([(R[d] / B[d] >= config.HIT_MULTIPLE).mean() for d in draws])),
                     "multiple": float(np.mean([R[d].sum() / B[d].sum() for d in draws])), "worst_film": np.nan,
                     "status": f"{len(draws)} draws"})

        # permutation test for S4: shuffle forecasts within the pool, same knapsack and floor
        f4 = forecasts["S4 Main model"]
        t_obs = [r for r in rows if r["block"] == block and r["strategy"] == "S4 Main model"][0]["profit"]
        perm = []
        for _ in range(N_PERM):
            fp = rng.permutation(f4)
            rp = solve_slate(B, s * fp - B, fam, tier, budget)
            perm.append(realized[rp.selected].sum())
        p_val = (1 + np.sum(np.array(perm) >= t_obs)) / (N_PERM + 1)
        for r in rows:
            if r["block"] == block and r["strategy"] == "S4 Main model":
                r["perm_p"] = float(p_val)

        # ranking metrics on the whole pool
        gain = pd.Series(realized).rank(pct=True).to_numpy()
        hit = R / B >= config.HIT_MULTIPLE
        k20 = max(1, int(round(0.2 * len(B))))
        for name, f in forecasts.items():
            if name.startswith("S0"):
                continue
            score = s * f - B
            top10, top20 = np.argsort(-score)[:10], np.argsort(-score)[:k20]
            rank_rows.append({"block": block, "strategy": name, "precision@10": hit[top10].mean(),
                              "precision@20%": hit[top20].mean(), "ndcg@20%": ndcg_at_k(score, gain, k20),
                              "spearman": spearmanr(score, realized)[0]})
    return pd.DataFrame(rows), pd.DataFrame(rank_rows)


def main() -> None:
    t0 = time.time()
    need = [config.PROCESSED / "films_train.parquet", config.PROCESSED / "films_test.parquet",
            config.ARTIFACTS / "results" / "step4_predictions.parquet"]
    missing = [str(p.relative_to(ROOT)) for p in need if not p.exists()]
    if missing:
        sys.exit("missing pipeline outputs: " + ", ".join(missing) + "\nrun `python run_pipeline.py` first")
    family = family_column()
    train = pd.read_parquet(need[0])
    test = pd.read_parquet(need[1])
    pred = pd.read_parquet(need[2])
    OUT.mkdir(parents=True, exist_ok=True)

    resid = build_residuals(pred)
    resid.to_parquet(OUT / "residuals.parquet", index=False)
    cand, contrib, counts = build_candidates(test, train, resid, family)
    cand.to_parquet(OUT / "candidates.parquet", index=False)
    contrib.to_parquet(OUT / "contrib.parquet", index=False)
    build_train_films(train, family).to_parquet(OUT / "train_films.parquet", index=False)
    print(f"candidates: {counts['candidates']}")

    main_eval = pred[(pred.model == MAIN) & (pred.set == "eval") & (pred.origin.isin(list(pl.BLOCKS)))]
    ev.reliability(main_eval).to_parquet(OUT / "reliability.parquet", index=False)
    rep, rank = replay(pred)
    rep.to_parquet(OUT / "replay.parquet", index=False)
    rank.to_parquet(OUT / "ranking.parquet", index=False)

    meta = {"built": time.strftime("%Y-%m-%d %H:%M"), "family_column": family, "main_model": MAIN, **counts,
            "replay": {"studio_share": config.STUDIO_SHARE, "budget_share": config.BUDGET_SHARE,
                       "random_draws": N_RANDOM, "permutations": N_PERM}}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")

    with zipfile.ZipFile(ROOT / "app" / "app_data.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(OUT.iterdir()):
            if f.suffix in (".parquet", ".json"):
                z.write(f, f.name)
    print(f"app data written to {OUT.relative_to(ROOT)} and app/app_data.zip in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
