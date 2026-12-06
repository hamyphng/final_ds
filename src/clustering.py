"""Step 3 (§6.2): pre-release project archetypes.

Pipeline (refit at every origin on its fit years only):
    inputs (pre-release, never revenue) -> impute (fit medians) -> standardize -> PCA (90% variance)
    -> K-means (k-means++, 20 restarts) or GMM (full / diagonal).
Method and k are chosen once on films <= CLUSTER_SELECTION_END (two-stage rule, §6.2) and frozen.
Revision 9: origins after the first are warm-started from the previous origin's archetypes
(previous model labels this origin's fit films -> archetype means in this origin's PCA space ->
K-means `init` / GMM `means_init`), then fitted on this origin's fit films only.
Clusters are matched across origins with the Hungarian algorithm on profile centroids (a check
after a warm start; normally the identity).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from src import config, features, genres

FAMILY_COLS = [f"fam_{features.slug(f)}" for f in genres.FAMILIES]
NUMERIC = ["log_budget_2017", "n_genres", "runtime", "month_sin", "month_cos"]
BINARY = (["budget_missing"] + FAMILY_COLS +
          ["is_sequel", "summer", "holiday", "lang_en", "us_production", "major_studio",
           "dir_no_history", "credits_missing"])
INPUTS = NUMERIC + BINARY
METHODS = {"kmeans": None, "gmm_full": "full", "gmm_diag": "diag"}
GMM_INIT = 3
GMM_REG = 1e-3


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
@dataclass
class ClusterPrep:
    family: str
    medians: dict = field(default_factory=dict)
    majors: list = field(default_factory=list)
    scaler: StandardScaler | None = None
    pca: PCA | None = None

    def raw(self, df: pd.DataFrame) -> pd.DataFrame:
        """Imputed input matrix (unscaled), one row per film."""
        x = pd.DataFrame(index=df.index)
        x["log_budget_2017"] = df["log_budget_2017"].where(df["credible_budget"] == 1).fillna(self.medians["log_budget_2017"])
        x["n_genres"] = df["n_genres"]
        x["runtime"] = df["runtime"].fillna(self.medians["runtime"])
        x["month_sin"], x["month_cos"] = df["month_sin"], df["month_cos"]
        x["budget_missing"] = (df["credible_budget"] != 1).astype(int)
        for fam, col in zip(genres.FAMILIES, FAMILY_COLS):
            x[col] = (df[self.family] == fam).astype(int)
        for c in ["is_sequel", "summer", "holiday", "lang_en", "us_production", "dir_no_history", "credits_missing"]:
            x[c] = df[c].fillna(0).astype(int)
        x["major_studio"] = features.major_studio_flag(df, self.majors)
        return x[INPUTS].astype(float)

    def fit(self, fit_df: pd.DataFrame) -> "ClusterPrep":
        cred = fit_df[fit_df["credible_budget"] == 1]
        self.medians = {"log_budget_2017": float(cred["log_budget_2017"].median()),
                        "runtime": float(fit_df["runtime"].median())}
        self.majors = features.fit_major_studios(fit_df)
        x = self.raw(fit_df)
        self.scaler = StandardScaler().fit(x)
        self.pca = PCA(n_components=config.CLUSTER_PCA_VARIANCE, svd_solver="full",
                       random_state=config.RANDOM_STATE).fit(self.scaler.transform(x))
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.pca.transform(self.scaler.transform(self.raw(df)))


def make_model(method: str, k: int, seed: int = config.RANDOM_STATE, init_centers: np.ndarray | None = None):
    """Fresh model; with `init_centers` (k x d) it is warm-started from those centres (one run)."""
    if method == "kmeans":
        if init_centers is not None:
            return KMeans(n_clusters=k, init=init_centers, n_init=1, random_state=seed)
        return KMeans(n_clusters=k, init="k-means++", n_init=config.CLUSTER_KMEANS_RESTARTS, random_state=seed)
    if init_centers is not None:
        return GaussianMixture(n_components=k, covariance_type=METHODS[method], n_init=1, means_init=init_centers,
                               reg_covar=GMM_REG, random_state=seed)
    return GaussianMixture(n_components=k, covariance_type=METHODS[method], n_init=GMM_INIT,
                           reg_covar=GMM_REG, random_state=seed)


# ---------------------------------------------------------------------------
# Selection on films <= CLUSTER_SELECTION_END (§6.2 step 3)
# ---------------------------------------------------------------------------
def bootstrap_ari(Z: np.ndarray, labels: np.ndarray, method: str, k: int, n_boot: int,
                  rng: np.random.Generator) -> np.ndarray:
    """Refit on bootstrap samples, assign all films, ARI against the full-data solution."""
    out = []
    for b in range(n_boot):
        idx = rng.integers(0, len(Z), len(Z))
        m = make_model(method, k, seed=config.RANDOM_STATE + b + 1).fit(Z[idx])
        out.append(adjusted_rand_score(labels, m.predict(Z)))
    return np.array(out)


def selection_grid(Z: np.ndarray, k_range=config.CLUSTER_K_RANGE, n_boot: int = config.CLUSTER_BOOTSTRAPS,
                   methods=tuple(METHODS)) -> pd.DataFrame:
    rows = []
    for method in methods:
        rng = np.random.default_rng(config.RANDOM_STATE)
        for k in k_range:
            m = make_model(method, k).fit(Z)
            lab = m.predict(Z)
            shares = np.bincount(lab, minlength=k) / len(lab)
            ari = bootstrap_ari(Z, lab, method, k, n_boot, rng)
            rows.append({
                "method": method, "k": k,
                "silhouette": silhouette_score(Z, lab) if len(set(lab)) > 1 else np.nan,
                "sse": m.inertia_ if method == "kmeans" else np.nan,
                "bic": m.bic(Z) if method != "kmeans" else np.nan,
                "median_ari": float(np.median(ari)), "ari_q10": float(np.quantile(ari, 0.1)),
                "min_share": float(shares.min()), "n_clusters_used": int((shares > 0).sum()),
            })
    g = pd.DataFrame(rows)
    g["stable"] = g["median_ari"] >= config.CLUSTER_MIN_ARI
    g["usable"] = (g["min_share"] >= config.CLUSTER_MIN_SHARE) & (g["n_clusters_used"] == g["k"])
    g["passes"] = g["stable"] & g["usable"]
    return g


def choose(grid: pd.DataFrame) -> dict | None:
    """Two-stage rule: k within each method among passing candidates, then between the two winners."""
    ok = grid[grid["passes"]]
    winners = []
    km = ok[ok["method"] == "kmeans"].sort_values(["silhouette", "k"], ascending=[False, True])
    if len(km):
        winners.append(km.iloc[0])
    gm = ok[ok["method"] != "kmeans"].sort_values(["bic", "k"], ascending=[True, True])
    if len(gm):
        winners.append(gm.iloc[0])
    if not winners:
        return None
    w = pd.DataFrame(winners).sort_values(["median_ari", "silhouette", "k"], ascending=[False, False, True])
    best = w.iloc[0]
    return {"method": best["method"], "k": int(best["k"]),
            "within_method_winners": w[["method", "k", "silhouette", "bic", "median_ari", "min_share"]].to_dict("records")}


# ---------------------------------------------------------------------------
# Per-origin fit, assignment and matching (§6.2 step 4)
# ---------------------------------------------------------------------------
@dataclass
class OriginClustering:
    name: str
    fit_end: int
    method: str
    k: int
    prep: ClusterPrep
    model: object
    relabel: dict = field(default_factory=dict)   # raw model label -> archetype id

    def predict(self, df: pd.DataFrame) -> pd.Series:
        raw = self.model.predict(self.prep.transform(df))
        return pd.Series([self.relabel.get(r, r) for r in raw], index=df.index, name="cluster")


def warm_start_centers(prev: "OriginClustering", prep: ClusterPrep, fit_df: pd.DataFrame) -> np.ndarray:
    """Archetype means of this origin's fit films (labelled by `prev`) in this origin's PCA space.

    Row j is archetype j. An archetype with no film here falls back to the fit-film mean."""
    Z = prep.transform(fit_df)
    lab = prev.predict(fit_df).to_numpy()
    return np.vstack([Z[lab == j].mean(0) if (lab == j).any() else Z.mean(0) for j in range(prev.k)])


def fit_origin(fit_df: pd.DataFrame, name: str, fit_end: int, method: str, k: int, family: str,
               init_from: "OriginClustering | None" = None) -> OriginClustering:
    """Fit prep + clustering on `fit_df` only; warm-start from `init_from` if given (Revision 9)."""
    prep = ClusterPrep(family).fit(fit_df)
    centers = warm_start_centers(init_from, prep, fit_df) if init_from is not None else None
    model = make_model(method, k, init_centers=centers).fit(prep.transform(fit_df))
    oc = OriginClustering(name, fit_end, method, k, prep, model)
    oc.relabel = {i: i for i in range(k)}   # warm start: raw label j already is archetype j
    return oc


def centroids(raw: pd.DataFrame, labels: pd.Series, ref_scaler: StandardScaler) -> pd.DataFrame:
    """Cluster means of the inputs on one common (reference) scale."""
    z = pd.DataFrame(ref_scaler.transform(raw), index=raw.index, columns=raw.columns)
    return z.groupby(labels.values).mean()


def order_reference(oc: OriginClustering, fit_df: pd.DataFrame) -> None:
    """Number the reference archetypes by mean (imputed) log budget, largest first."""
    raw_lab = pd.Series(oc.model.predict(oc.prep.transform(fit_df)), index=fit_df.index)
    budget = oc.prep.raw(fit_df)["log_budget_2017"].groupby(raw_lab).mean().sort_values(ascending=False)
    oc.relabel = {int(r): i for i, r in enumerate(budget.index)}


def match_to(prev: OriginClustering, cur: OriginClustering, films: pd.DataFrame, ref_scaler: StandardScaler) -> float:
    """Relabel `cur` so its clusters line up with `prev` (Hungarian on centroid distances).

    Centroids are computed on `films` (the current origin's fit films) using each origin's own
    inputs, on the reference scale. Returns the matched total distance.
    """
    raw_cur = cur.prep.raw(films)
    lab_cur = pd.Series(cur.model.predict(cur.prep.transform(films)), index=films.index)
    lab_prev = prev.predict(films)
    c_cur = centroids(raw_cur, lab_cur, ref_scaler)
    c_prev = centroids(prev.prep.raw(films), lab_prev, ref_scaler)
    cost = np.linalg.norm(c_cur.to_numpy()[:, None, :] - c_prev.to_numpy()[None, :, :], axis=2)
    r, c = linear_sum_assignment(cost)
    cur.relabel = {int(c_cur.index[i]): int(c_prev.index[j]) for i, j in zip(r, c)}
    return float(cost[r, c].sum())


# ---------------------------------------------------------------------------
# Profiles and names
# ---------------------------------------------------------------------------
def profile(df: pd.DataFrame, labels: pd.Series, family: str) -> pd.DataFrame:
    """Who is in each archetype, and how it performed (credible-budget films with a multiple)."""
    d = df.assign(cluster=labels.values)
    rows = []
    for c, g in d.groupby("cluster"):
        cred = g[g["credible_budget"] == 1]
        m = g[g["multiple_ok"] == 1]["multiple"]
        fam = g[family].value_counts(normalize=True)
        months = g["release_month"].value_counts().head(3).index.astype(int).tolist()
        rows.append({
            "cluster": c, "n": len(g), "share": len(g) / len(d),
            "median_budget": cred["budget_2017"].median(), "budget_known": len(cred) / len(g),
            "top_family": fam.index[0], "top_family_share": fam.iloc[0],
            "sequel": g["is_sequel"].mean(), "major_studio": g["major_studio"].mean(),
            "english": g["lang_en"].mean(), "us": g["us_production"].mean(),
            "summer": g["summer"].mean(), "holiday": g["holiday"].mean(),
            "no_dir_history": g["dir_no_history"].mean(), "runtime": g["runtime"].median(),
            "top_months": months,
            "n_multiple": len(m), "median_multiple": m.median(),
            "q25_multiple": m.quantile(0.25), "q75_multiple": m.quantile(0.75),
            "p10_multiple": m.quantile(0.10), "hit_rate": (m >= config.HIT_MULTIPLE).mean(),
            "median_revenue": g["revenue_2017"].median(),
        })
    return pd.DataFrame(rows).set_index("cluster")


MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def name_archetypes(prof: pd.DataFrame, tier_edges: tuple[float, float]) -> pd.DataFrame:
    """Draft a short name and one-line description per archetype from its profile (rule-based)."""
    from src.plots import dollars
    q1, q2 = tier_edges
    out = []
    for c, p in prof.iterrows():
        parts = []
        if p["budget_known"] < 0.5:
            parts.append("Unknown-budget")
        elif p["median_budget"] >= q2:
            parts.append("Big-budget")
        elif p["median_budget"] >= q1:
            parts.append("Mid-budget")
        else:
            parts.append("Low-budget")
        if p["sequel"] >= 0.4:
            parts.append("franchise")
        if p["english"] < 0.5:
            parts.append("non-English")
        elif p["us"] < 0.4:
            parts.append("non-US")
        elif p["major_studio"] >= 0.6:
            parts.append("studio")
        fam = p["top_family"] if p["top_family_share"] >= 0.5 else "mixed-genre"
        parts.append(fam.split(" / ")[0].lower() if fam != "mixed-genre" else fam)
        if p["holiday"] >= 0.35:
            parts.append("(holiday)")
        elif p["summer"] >= 0.6:
            parts.append("(summer)")
        name = " ".join(parts)
        desc = (f"{p['n']:.0f} films ({p['share']:.0%}); median budget "
                f"{dollars(p['median_budget']) if pd.notna(p['median_budget']) else 'n/a'} "
                f"({p['budget_known']:.0%} known); {p['top_family_share']:.0%} {p['top_family']}; "
                f"{p['sequel']:.0%} sequels, {p['major_studio']:.0%} major studio, {p['english']:.0%} English; "
                f"mostly {', '.join(MONTHS[m - 1] for m in p['top_months'])}.")
        out.append({"cluster": c, "name": name, "description": desc})
    names = pd.DataFrame(out).set_index("cluster")
    dup = names["name"].duplicated(keep=False)
    names.loc[dup, "name"] = [f"{n} #{c}" for n, c in zip(names.loc[dup, "name"], names.index[dup])]
    return names
