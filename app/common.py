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
MUTED, TEXT, TEXT2, GRID, BASELINE = "#bdbdbd", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif'
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DIVERGING = [[0, RED], [0.5, "#efefef"], [1, BLUE]]

ORIGIN_LABEL = {o["planner"]: f"{o['planner']} · market ≤ {o['fit_end']}" for o in config.ORIGINS}
ORIGIN_LABEL[pl.FORWARD] = f"{pl.FORWARD} · market ≤ {config.FORWARD_MODEL['fit_end']}"
FIT_END = {o["planner"]: o["fit_end"] for o in config.ORIGINS} | {pl.FORWARD: config.FORWARD_MODEL["fit_end"]}
STANCES = {"Aggressive": "aggressive", "Balanced": "balanced", "Conservative": "conservative"}

# Widget keys that must survive page switches
PERSIST = ["s", "block", "market_origin", "stance", "w", "rho", "hmax"]


CSS = f"""
<style>
html, body, [class*="css"] {{ font-family: {FONT}; }}
.block-container {{ max-width: 1320px; padding-top: 2.2rem; padding-bottom: 4rem; }}
h1 {{ letter-spacing: -0.02em; margin-bottom: .15rem !important; }}
h2, h3 {{ letter-spacing: -0.01em; margin-top: 1.4rem !important; }}
[data-testid="stCaptionContainer"] {{ color: {TEXT2}; }}
/* stat tiles */
[data-testid="stMetric"] {{ background: #fff; border: 1px solid rgba(11,11,11,.10); border-radius: 10px;
    padding: 12px 16px 10px; }}
[data-testid="stMetricLabel"] p {{ color: {TEXT2}; font-size: .8rem; }}
[data-testid="stMetricDelta"] {{ font-size: .8rem; }}
/* charts sit in a quiet card */
[data-testid="stPlotlyChart"] {{ border: 1px solid rgba(11,11,11,.08); border-radius: 10px; padding: 6px 6px 2px;
    background: #fff; }}
[data-testid="stExpander"] details {{ border-color: rgba(11,11,11,.10); border-radius: 10px; }}
[data-testid="stSidebar"] h3 {{ font-size: .75rem; text-transform: uppercase; letter-spacing: .06em; color: {TEXT2}; }}
.kicker {{ font-size: .75rem; font-weight: 600; text-transform: uppercase; letter-spacing: .08em; color: {TEXT2};
    margin-bottom: .1rem; }}
.page-card .kicker {{ margin-bottom: .35rem; }}
.page-card p {{ color: {TEXT2}; font-size: .9rem; margin-bottom: 0; }}
footer, [data-testid="stAppDeployButton"] {{ display: none !important; }}
</style>
"""


def page_setup(title: str, icon: str = "🎬") -> None:
    st.set_page_config(page_title=f"{title} · Film Slate DSS", page_icon=icon, layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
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


def kicker(text: str) -> None:
    """Small uppercase label above a page title (phase · decisions)."""
    st.markdown(f'<div class="kicker">{text}</div>', unsafe_allow_html=True)


def plotly_layout(fig, height: int = 360, **kw):
    """House chart style: hairline solid grid, recessive axes in secondary ink, left-aligned title, legend only for
    two or more series, thin rounded bars, white-ringed markers, quiet tooltip."""
    title = kw.pop("title", None)
    n_series = sum(1 for t in fig.data if t.showlegend is not False and t.type not in ("heatmap", "waterfall"))
    fig.update_layout(
        height=height, margin=dict(l=8, r=12, t=52 if title else 16, b=8),
        font=dict(family=FONT, size=12, color=TEXT),
        title=dict(text=title, x=0, xanchor="left", y=0.97, font=dict(size=14, color=TEXT)) if title else None,
        plot_bgcolor="white", paper_bgcolor="white",
        legend=dict(orientation="h", x=0, xanchor="left", y=-0.16, yanchor="top", font=dict(color=TEXT2, size=11),
                    bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="white", bordercolor=GRID, font=dict(family=FONT, color=TEXT, size=12)),
        bargap=0.35, bargroupgap=0.12, barcornerradius=4,
        modebar=dict(bgcolor="rgba(0,0,0,0)", color=BASELINE, activecolor=TEXT2),
    )
    if any(t.type == "histogram" for t in fig.data):
        fig.update_layout(bargap=0.08)              # a histogram's bins touch: only a hairline gap
    if n_series < 2 and "showlegend" not in kw:
        fig.update_layout(showlegend=False)
    fig.update_layout(**kw)
    heat = any(t.type == "heatmap" for t in fig.data)
    axis = dict(showgrid=not heat, gridcolor=GRID, gridwidth=1, zeroline=False, showline=not heat, linecolor=BASELINE,
                linewidth=1, ticks="", tickfont=dict(color=TEXT2, size=11), title_font=dict(color=TEXT2, size=12))
    fig.update_xaxes(**axis)
    fig.update_yaxes(**(axis | dict(showline=False)))
    fig.update_traces(marker_line=dict(color="white", width=1.5), selector=dict(type="scatter", mode="markers"))
    fig.update_annotations(font=dict(color=TEXT2, size=11))
    # end labels outside horizontal bars: in text ink, with room so they are never clipped
    fig.update_traces(textfont=dict(color=TEXT2, size=11), cliponaxis=False, selector=dict(type="bar"))
    hb = [t for t in fig.data if t.type == "bar" and t.orientation == "h" and t.text is not None and t.x is not None]
    if hb and not any(t.base is not None for t in hb):
        xmax = max(float(np.nanmax(np.asarray(t.x, float))) for t in hb)
        if xmax > 0 and fig.layout.xaxis.range is None:
            fig.update_xaxes(range=[0, xmax * 1.18])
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
        st.warning("This page needs the per-film data. **Upload `app/app_data.zip` in the sidebar (left).** "
                   "Build it locally with `python run_pipeline.py` then `python app/build_data.py`.")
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
            st.caption("Per-film data: **not loaded** (pages 2–3 and part of 4 need it). "
                       "Upload `app/app_data.zip` (built with `python app/build_data.py`):")
            up = st.file_uploader("Upload app_data.zip", type="zip", key="sidebar_upload")
            if up is not None:
                try:
                    st.session_state["uploaded_app_data"] = read_zip(up.getvalue())
                    st.rerun()
                except Exception as e:  # noqa: BLE001
                    st.error(f"Could not read the zip: {e}")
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
