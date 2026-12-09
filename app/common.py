"""Shared helpers for the Streamlit pages: paths, cached loaders, sidebar, formatting, palette."""
from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src import config, planner as pl  # noqa: E402

APP_DATA = ROOT / "app" / "data"
ORIGINS_DIR = config.ARTIFACTS / "origins"
RESULTS = config.ARTIFACTS / "results"
APP_FILES = ["candidates", "contrib", "residuals", "train_films", "replay", "ranking", "reliability"]

# Palette from src/plots.py (dataviz reference palette)
BLUE, ORANGE, GREEN, YELLOW, PINK, DGREEN, PURPLE, RED = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac",
                                                          "#008a17", "#6a4ce2", "#ec4647"]
CATEGORICAL = [BLUE, ORANGE, GREEN, YELLOW, PINK, DGREEN, PURPLE, RED]
MUTED, TEXT2, GRID = "#bdbdbd", "#666666", "#e6e6e6"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DIVERGING = [[0, RED], [0.5, "#efefef"], [1, BLUE]]

ORIGIN_LABEL = {o["planner"]: f"{o['planner']} · market ≤ {o['fit_end']}" for o in config.ORIGINS}
ORIGIN_LABEL[pl.FORWARD] = f"{pl.FORWARD} · market ≤ {config.FORWARD_MODEL['fit_end']}"
FIT_END = {o["planner"]: o["fit_end"] for o in config.ORIGINS} | {pl.FORWARD: config.FORWARD_MODEL["fit_end"]}
STANCES = {"Aggressive": "aggressive", "Balanced": "balanced", "Conservative": "conservative"}

# Widget keys that must survive page switches
PERSIST = ["s", "block", "market_origin", "stance", "w", "rho", "hmax"]


def page_setup(title: str, icon: str = "🎬") -> None:
    st.set_page_config(page_title=f"{title} · Film Slate DSS", page_icon=icon, layout="wide")
    for k in PERSIST:                       # keep widget values when the user changes page
        if k in st.session_state:
            st.session_state[k] = st.session_state[k]
    st.session_state.setdefault("hypotheticals", [])
    st.session_state.setdefault("decision_log", [])


def money(x: float, digits: int = 1) -> str:
    if x is None or not np.isfinite(x):
        return "—"
    sign = "−" if x < 0 else ""
    x = abs(x)
    for div, suf in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if x >= div:
            return f"{sign}${x / div:.{digits}f}{suf}"
    return f"{sign}${x:.0f}"


def pct(x: float, digits: int = 0) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x:.{digits}%}"


def plotly_layout(fig, height: int = 360, **kw):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10), font=dict(size=12),
                      plot_bgcolor="white", paper_bgcolor="white", legend=dict(orientation="h", y=-0.2), **kw)
    fig.update_xaxes(showgrid=True, gridcolor=GRID, zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False)
    return fig


# ---------------------------------------------------------------------------
# Frozen artifacts committed to the repository (always available)
# ---------------------------------------------------------------------------
@st.cache_data
def scorecard(origin: str) -> pd.DataFrame:
    d = pd.read_csv(ORIGINS_DIR / origin / "scorecard_cells.csv", index_col=0)
    d.index.name = "group"
    return d


@st.cache_data
def archetypes(origin: str) -> pd.DataFrame:
    return pd.read_csv(ORIGINS_DIR / origin / "archetypes.csv")


@st.cache_data
def tier_edges(origin: str) -> dict:
    return json.loads((ORIGINS_DIR / origin / "tier_edges.json").read_text(encoding="utf-8"))


@st.cache_data
def conformal(origin: str) -> pd.DataFrame:
    return pd.read_csv(ORIGINS_DIR / origin / "conformal.csv")


@st.cache_data
def result(name: str) -> pd.DataFrame | None:
    p = RESULTS / f"{name}.csv"
    return pd.read_csv(p) if p.exists() else None


@st.cache_resource
def models(origin: str) -> dict:
    return joblib.load(ORIGINS_DIR / origin / "models.joblib")


@st.cache_resource
def clustering(origin: str):
    return joblib.load(ORIGINS_DIR / origin / "clustering.joblib")


# ---------------------------------------------------------------------------
# Per-film app data (built by app/build_data.py from the Kaggle files)
# ---------------------------------------------------------------------------
@st.cache_data
def _read_app_dir() -> dict | None:
    if not (APP_DATA / "candidates.parquet").exists():
        return None
    out = {f: pd.read_parquet(APP_DATA / f"{f}.parquet") for f in APP_FILES if (APP_DATA / f"{f}.parquet").exists()}
    meta = APP_DATA / "meta.json"
    out["meta"] = json.loads(meta.read_text(encoding="utf-8")) if meta.exists() else {}
    return out


def read_zip(data: bytes) -> dict:
    out = {}
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for name in z.namelist():
            stem = Path(name).stem
            if name.endswith(".parquet") and stem in APP_FILES:
                out[stem] = pd.read_parquet(io.BytesIO(z.read(name)))
            elif name.endswith("meta.json"):
                out["meta"] = json.loads(z.read(name))
    if "candidates" not in out:
        raise ValueError("this zip has no candidates.parquet; build it with `python app/build_data.py`")
    return out


def app_data() -> dict | None:
    return _read_app_dir() or st.session_state.get("uploaded_app_data")


def require_app_data() -> dict:
    d = app_data()
    if d is None:
        st.warning("This page needs the per-film data built from the Kaggle files. Run `python run_pipeline.py` "
                   "then `python app/build_data.py` locally, and either commit `app/data/` or upload "
                   "`app/app_data.zip` on the Home page.")
        st.stop()
    return d


def residual_sets(origin: str) -> dict[str, np.ndarray]:
    r = app_data()["residuals"]
    r = r[r.origin == origin]
    return {t: g["r"].to_numpy() for t, g in r.groupby("tier")} | {"pooled": r["r"].to_numpy()}


# ---------------------------------------------------------------------------
# Sidebar shared by all pages
# ---------------------------------------------------------------------------
def sidebar_common(show_block: bool = True) -> tuple[float, str]:
    with st.sidebar:
        st.markdown("### Global settings")
        s = st.slider("Studio share of box office, s", 0.30, 0.60, value=st.session_state.get("s", config.STUDIO_SHARE),
                      step=0.05, key="s", help="Studio-profit proxy π = s·R − B. Break-even multiple = 1/s.")
        st.caption(f"Break-even multiple 1/s = **{1 / s:.2f}×**")
        block = st.session_state.get("block", "D")
        if show_block:
            block = st.selectbox("Planning block (origin model)", list(pl.BLOCKS), index=list(pl.BLOCKS).index(block),
                                 format_func=lambda o: f"{pl.BLOCK_LABEL[o]} · model {o}", key="block",
                                 help="Candidates released in this block are scored by the model of origin "
                                      f"{block}: fit ≤ {FIT_END[block]}, so it never saw later films (§11.1).")
        d = app_data()
        st.divider()
        if d is None:
            st.caption("Per-film data: **not loaded** (pages 2–3 and part of 4 need it).")
        else:
            st.caption(f"Per-film data built {d.get('meta', {}).get('built', '?')}.")
        st.caption("Frozen artifacts only: no model is retrained in the app.")
    return s, block


# ---------------------------------------------------------------------------
# Scoring a hand-entered project with a frozen origin model (page 2)
# ---------------------------------------------------------------------------
def score_project(row: pd.DataFrame, origin: str, s: float) -> dict:
    """Same steps as for a real candidate: LightGBM calibrated median forecast (no smearing), Mondrian conformal by tier,
    P(M >= m) from the tier's calibration residuals, archetype from the origin's clustering."""
    from src.conformal import MondrianConformal

    m = models(origin)["lgbm"]
    yhat, contrib = pl.score_lgbm(m, row)
    e = tier_edges(origin)
    tier = pl.tier_of(row, (e["low_mid"], e["mid_high"]))
    res = residual_sets(origin)
    r = app_data()["residuals"]
    r = r[r.origin == origin]
    q = MondrianConformal().fit(r["tier"], r["r"].to_numpy()).quantiles(pd.Series(tier)).iloc[0]
    conf = conformal(origin)
    smear = float(conf.loc[conf.model == "lgbm", "smear"].iloc[0])
    y = float(yhat[0])
    budget = float(row["budget_2017"].iloc[0]) if row["credible_budget"].iloc[0] == 1 else np.nan
    try:
        cluster = int(clustering(origin).predict(row).iloc[0])
        names = archetypes(origin).set_index("cluster")["name"]
        arch = names.get(cluster, f"cluster {cluster}")
    except Exception:  # noqa: BLE001
        cluster, arch = np.nan, "—"
    c = contrib.iloc[0].drop("base_value")
    top = c.reindex(c.abs().sort_values(ascending=False).index[:3])
    return {
        "id": -(len(st.session_state.get("hypotheticals", [])) + 1), "title": row["title"].iloc[0],
        "year": int(row["year"].iloc[0]), "release_dt": row["release_dt"].iloc[0], "origin": origin,
        "block": pl.BLOCK_LABEL.get(origin, "2018+ (forward)"), "family": row["family_first"].iloc[0], "tier": tier[0],
        "is_sequel": int(row["is_sequel"].iloc[0]), "budget": budget, "yhat": y, "smear": smear,
        "lo": y + q["lo"], "hi": y + q["hi"], "lb25": y + q["q25"], "cluster": cluster, "archetype": arch,
        "R_med": float(pl.median_revenue([y], tier, res)[0]), "R_q25": np.exp(y + q["q25"]) - 1,
        "R_lo": np.exp(y + q["lo"]) - 1, "R_hi": np.exp(y + q["hi"]) - 1,
        "p_hit": pl.p_multiple([y], [budget], tier, res, 2.0)[0],
        "drivers": "; ".join(f"{f} {v:+.2f}" for f, v in top.items()),
        "hypothetical": True, "_contrib": contrib.iloc[0].to_dict(),
    }
