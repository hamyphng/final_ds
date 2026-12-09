"""Page 1, intelligence: family x tier heatmap with n and year filter; project-archetype (cluster) profiles."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # app/ (for `common`)
import common as cm  # noqa: E402
from src import genres, scorecard as sc  # noqa: E402

cm.page_setup("Market scorecard")
s, _ = cm.sidebar_common(show_block=False)

METRICS = {"median_multiple": ("Median multiple (R/B)", "{:.2f}×"), "hit_rate": ("Hit rate (M ≥ 2)", "{:.0%}"),
           "p10_multiple": ("P10 multiple (downside)", "{:.2f}×"), "median_revenue": ("Median revenue (2017 $)", None),
           "iqr_multiple": ("IQR of multiple (spread)", "{:.2f}")}

with st.sidebar:
    st.markdown("### Market view")
    origin = st.selectbox("Market as known at", list(cm.ORIGIN_LABEL), index=4, format_func=cm.ORIGIN_LABEL.get,
                          key="market_origin", help="Each origin's scorecard and archetypes use only films released "
                                                    "up to its fit year, so they show what a committee knew then.")
    metric = st.radio("Heatmap metric", list(METRICS), format_func=lambda m: METRICS[m][0])
    fams = st.multiselect("Genre families", sc.GRID_FAMILIES, default=sc.GRID_FAMILIES)

cm.kicker("01 · Intelligence · D1 prioritise · D2 avoid or cap")
st.title("Market scorecard")
st.caption(f"Films with a "
           f"credible budget released ≤ {cm.FIT_END[origin]}; multiples and hit rates use films with revenue ≥ $10k. "
           f"Cells with n < 30 are greyed out.")

card = cm.scorecard(origin)
edges = cm.tier_edges(origin)
labels = edges["labels"]
cells = card[card.level == "cell"].copy()
cells[["family", "tier"]] = cells.index.to_series().str.split(" · ", expand=True).to_numpy()
cells = cells[cells.family.isin(fams)]
tiers = card[card.level == "tier"]

# ---- KPI row -------------------------------------------------------------------------------------------------------
n_total = tiers["n"].sum()
hit = (tiers["hit_rate"] * tiers["n"]).sum() / n_total
ok = cells[~cells.thin.astype(bool)]
best = ok["median_multiple"].idxmax() if len(ok) else None
worst = ok["p10_multiple"].idxmin() if len(ok) else None
k = st.columns(4)
k[0].metric("Films with a multiple", f"{int(n_total):,}")
k[1].metric("Hit rate (M ≥ 2), all tiers", cm.pct(hit))
k[2].metric("Best median multiple", f"{ok.loc[best, 'median_multiple']:.2f}×" if best else "—", best, delta_color="off", delta_arrow="off")
k[3].metric("Worst downside (P10)", f"{ok.loc[worst, 'p10_multiple']:.2f}×" if worst else "—", worst, delta_color="off", delta_arrow="off")

# ---- Heatmap ---------------------------------------------------------------------------------------------------------
left, right = st.columns([1.25, 1])
with left:
    st.subheader("Genre family × budget tier")
    z = cells.pivot(index="family", columns="tier", values=metric).reindex(index=[f for f in sc.GRID_FAMILIES if f in fams], columns=sc.TIERS)
    n = cells.pivot(index="family", columns="tier", values="n").reindex_like(z)
    thin = cells.pivot(index="family", columns="tier", values="thin").reindex_like(z).astype(bool)
    fmt = METRICS[metric][1]
    text = [[(cm.money(v) if fmt is None else fmt.format(v)) + f"<br>n={int(nn)}" + (" · thin" if t else "")
             if pd.notna(v) else "" for v, nn, t in zip(zr, nr, tr)] for zr, nr, tr in zip(z.values, n.values, thin.values)]
    zz = z.where(~thin)
    fig = go.Figure(go.Heatmap(z=zz.values, x=[labels[t] for t in z.columns], y=z.index, text=text, texttemplate="%{text}",
                               colorscale=[[i / (len(cm.SEQ) - 1), c] for i, c in enumerate(cm.SEQ)], showscale=False,
                               hovertemplate="%{y} · %{x}<br>%{text}<extra></extra>", xgap=3, ygap=3))
    fig.add_trace(go.Heatmap(z=np.where(thin.values, 1, np.nan), x=[labels[t] for t in z.columns], y=z.index,
                             colorscale=[[0, "#eeeeee"], [1, "#eeeeee"]], showscale=False, hoverinfo="skip", xgap=3, ygap=3))
    fig.data = (fig.data[1], fig.data[0])
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(cm.plotly_layout(fig, height=340, title=METRICS[metric][0]), width="stretch")
    other = card[card.level == "other"].iloc[0]
    st.caption(f"Other (Documentary, TV Movie), pooled: n = {int(other['n'])}, median multiple {other['median_multiple']:.2f}×, "
               f"hit rate {other['hit_rate']:.0%}{' (thin)' if bool(other['thin']) else ''}.")

# ---- Risk-return map -------------------------------------------------------------------------------------------------
arch = cm.archetypes(origin)
with right:
    st.subheader("Risk–return map")
    fig = go.Figure()
    okc = cells[~cells.thin.astype(bool)]
    fig.add_trace(go.Scatter(x=okc.p10_multiple, y=okc.median_multiple, mode="markers", name="family × tier cell",
                             marker=dict(size=np.sqrt(okc.n) * 2.2, color=cm.BLUE, opacity=0.45, line=dict(width=2, color="white")),
                             text=okc.index, customdata=np.c_[okc.n, okc.hit_rate],
                             hovertemplate="%{text}<br>median %{y:.2f}× · P10 %{x:.2f}×<br>n=%{customdata[0]:.0f}, hit %{customdata[1]:.0%}<extra></extra>"))
    # direct labels point away from the crowd: right of the median P10 -> label on the left, and vice versa;
    # vertical neighbours alternate above / below so close archetypes do not collide
    order = arch.median_multiple.rank(method="first").astype(int)
    label_pos = [("top " if k % 2 else "bottom ") + ("left" if x > arch.p10_multiple.median() else "right")
                 for x, k in zip(arch.p10_multiple, order)]
    fig.add_trace(go.Scatter(x=arch.p10_multiple, y=arch.median_multiple, mode="markers+text", name="archetype (cluster)",
                             marker=dict(size=13, color=cm.ORANGE, symbol="diamond", line=dict(width=2, color="white")),
                             text=arch["name"], textposition=label_pos, textfont=dict(size=10, color=cm.TEXT),
                             cliponaxis=False,
                             customdata=np.c_[arch.n_multiple, arch.hit_rate],
                             hovertemplate="%{text}<br>median %{y:.2f}× · P10 %{x:.2f}×<br>n=%{customdata[0]:.0f}, hit %{customdata[1]:.0%}<extra></extra>"))
    fig.add_hline(y=2, line=dict(color=cm.MUTED, dash="dot"))
    fig.add_hline(y=1 / s, line=dict(color=cm.RED, dash="dot"), annotation_text=f"break-even 1/s = {1 / s:.1f}×",
                  annotation_font_color=cm.TEXT2)
    fig.update_xaxes(title="P10 multiple (bad-case outcome) →  safer")
    fig.update_yaxes(title="median multiple → more typical upside")
    st.plotly_chart(cm.plotly_layout(fig, height=380), width="stretch")
    st.caption("Up and right is better on both axes. Circle size ∝ √n of the cell; archetypes are labelled diamonds. Thin cells are hidden.")

# ---- Archetypes ------------------------------------------------------------------------------------------------------
st.subheader("Project archetypes (clusters of pre-release profiles)")
st.caption("Formed from pre-release features only (budget, genres, sequel, timing, runtime, language, studio); "
           "returns are described afterwards, never used to form them.")
cols = st.columns(len(arch))
for col, (_, a) in zip(cols, arch.iterrows()):
    with col:
        with st.container(border=True):
            st.markdown(f"**{a['name']}**")
            st.caption(a["description"])
            st.metric("Median multiple", f"{a['median_multiple']:.2f}×")
            st.metric("Hit rate", cm.pct(a["hit_rate"]))
            st.metric("P10 multiple", f"{a['p10_multiple']:.2f}×")

agree = cm.result("step3_cluster_vs_cell_agreement")
eps = cm.result("step3_cluster_vs_cell_epsilon2")
if agree is not None and eps is not None:
    with st.expander("Do archetypes separate returns better than family × tier cells?"):
        c1, c2 = st.columns(2)
        c1.dataframe(agree.rename(columns={"Unnamed: 0": ""}).round(3), hide_index=True, width="stretch")
        c2.dataframe(eps.rename(columns={"Unnamed: 0": "grouping"})[["grouping", "groups", "n", "p", "epsilon2"]].round(4),
                     hide_index=True, width="stretch")
        st.caption("Kruskal–Wallis ε² of the log multiple: larger = the grouping separates returns more. "
                   "Associations, not causal effects.")

# ---- Trends (needs per-film data) ----------------------------------------------------------------------------------
st.subheader("Trends by release year")
d = cm.app_data()
if d is None or "train_films" not in d:
    st.info("Trends need the per-film data (see Home page).")
else:
    t = d["train_films"]
    t = t[(t.in_window == 1) & (t.year <= cm.FIT_END[origin]) & (t.family.isin(fams + [genres.OTHER]))]
    yr = st.slider("Years", 1990, int(cm.FIT_END[origin]), (1995, int(cm.FIT_END[origin])))
    t = t[t.year.between(*yr)]
    cred = t[t.credible_budget == 1]
    g = pd.DataFrame({
        "films": t.groupby("year").size(),
        "median budget": cred.groupby("year").budget_2017.median(),
        "median revenue": cred.groupby("year").revenue_2017.median(),
        "hit rate": cred[cred.multiple_ok == 1].groupby("year").multiple.apply(lambda m: (m >= 2).mean()),
        "sequel share": t.groupby("year").is_sequel.mean(),
    })
    c1, c2 = st.columns(2)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=g.index, y=g["median budget"], name="median budget", line=dict(color=cm.BLUE, width=2)))
    fig.add_trace(go.Scatter(x=g.index, y=g["median revenue"], name="median revenue", line=dict(color=cm.ORANGE, width=2)))
    fig.update_yaxes(title="2017 $", type="log")
    c1.plotly_chart(cm.plotly_layout(fig, height=300, title="Budget and revenue (credible-budget films)"), width="stretch")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=g.index, y=g["hit rate"], name="hit rate (M ≥ 2)", line=dict(color=cm.BLUE, width=2)))
    fig.add_trace(go.Scatter(x=g.index, y=g["sequel share"], name="sequel share", line=dict(color=cm.GREEN, width=2)))
    fig.update_yaxes(tickformat=".0%")
    c2.plotly_chart(cm.plotly_layout(fig, height=300, title="Hit rate and sequel share"), width="stretch")
    st.caption(f"{len(t):,} films in the selection; yearly values on small n are noisy.")
