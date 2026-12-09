"""Page 2, design: candidate or hypothetical project -> median forecast, 80% interval, P(M>=2), P(M>=1/s), archetype, SHAP."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # app/ (for `common`)
import common as cm  # noqa: E402
from src import config, genres, planner as pl  # noqa: E402

cm.page_setup("Forecast explorer")
s, block = cm.sidebar_common()
d = cm.require_app_data()

cm.kicker("02 · Design · D3 back, condition or drop one project")
st.title("Forecast explorer")
st.caption("Forecast made about 4 weeks before release by "
           "the frozen origin model for the project's release block. Money in 2017 $.")

mode = st.radio("Project", ["Candidate from the pool (test.csv)", "Hypothetical project (enter by hand)"], horizontal=True)

proj, contrib = None, None
if mode.startswith("Candidate"):
    cand = d["candidates"]
    pool = cand[cand.origin == block]
    c1, c2 = st.columns([1, 2])
    fam = c1.selectbox("Family", ["All"] + list(genres.FAMILIES))
    if fam != "All":
        pool = pool[pool.family == fam]
    if pool.empty:
        st.info("No candidate in this family for this block.")
        st.stop()
    pool = pool.sort_values("R_med", ascending=False)
    pick = c2.selectbox(f"Candidate ({len(pool)} in {pl.BLOCK_LABEL[block]}, sorted by median forecast)", pool["id"],
                        format_func=lambda i: f"{pool.set_index('id').loc[i, 'title']} ({int(pool.set_index('id').loc[i, 'year'])})")
    proj = pool.set_index("id").loc[pick].to_dict() | {"id": pick}
    cb = d.get("contrib")
    if cb is not None:
        row = cb[(cb.id == pick) & (cb.origin == block)]
        if len(row):
            contrib = row.drop(columns=["id", "origin"]).iloc[0]
    st.caption("Treated as a hypothetical pitch: its actual box office is not shown.")
else:
    with st.form("hypo"):
        c1, c2, c3 = st.columns(3)
        title = c1.text_input("Working title", "Untitled project")
        date = c1.date_input("Planned release date", pd.Timestamp("2018-07-13"), min_value=pd.Timestamp("2010-01-01"),
                             max_value=pd.Timestamp("2022-12-31"))
        gl = c1.multiselect("Genres (first = primary)", genres.ALL_GENRES, default=["Action", "Adventure"])
        budget = c2.number_input("Production budget, 2017 $M (0 = unknown)", 0.0, 500.0, 60.0, step=5.0)
        runtime = c2.number_input("Runtime, minutes (0 = unknown)", 0, 240, 110)
        major = c2.checkbox("Major studio involved", True)
        n_comp = c2.number_input("Number of production companies", 1, 10, 2)
        lang = c2.checkbox("Original language English", True)
        us = c2.checkbox("US production", True)
        seq = c3.checkbox("Sequel / franchise follow-up", False)
        coll_n = c3.number_input("Earlier films in the franchise", 0, 20, 1)
        coll_rev = c3.number_input("Mean revenue of earlier franchise films, $M", 0.0, 3000.0, 300.0)
        dir_n = c3.number_input("Director: earlier films in the data", 0, 30, 0)
        dir_rev = c3.number_input("Director: mean revenue of earlier films, $M", 0.0, 3000.0, 0.0)
        cast_n = c3.number_input("Top-3 cast: earlier films in the data", 0, 60, 0)
        cast_rev = c3.number_input("Top-3 cast: mean revenue of earlier films, $M", 0.0, 3000.0, 0.0)
        go_ = st.form_submit_button("Score project", type="primary")
    if go_ or "hypo_last" in st.session_state:
        if go_:
            ts = pd.Timestamp(date)
            origin = pl.origin_for_year(ts.year)
            if origin is None:
                st.error("Release dates before 2010 have no valid origin model.")
                st.stop()
            if not gl:
                st.error("Pick at least one genre.")
                st.stop()
            majors = cm.models(origin)["lgbm"].design.majors
            row = pl.hypothetical_row(
                title=title, release_date=ts, genre_names=gl, budget_2017=budget * 1e6 if budget > 0 else None,
                runtime=runtime or None, lang_en=lang, us_production=us, major_studio=major, majors=majors,
                n_companies=int(n_comp), is_sequel=seq, collection_prior_films=int(coll_n),
                collection_prior_mean_rev=coll_rev * 1e6 if coll_rev else None, dir_prior_films=int(dir_n),
                dir_prior_mean_rev=dir_rev * 1e6 if dir_rev else None, cast_prior_films=int(cast_n),
                cast_prior_mean_rev=cast_rev * 1e6 if cast_rev else None)
            st.session_state["hypo_last"] = cm.score_project(row, origin, s)
        proj = st.session_state["hypo_last"]
        contrib = pd.Series(proj["_contrib"])
        origin = proj["origin"]
        st.caption(f"Scored by model **{origin}** (fit ≤ {cm.FIT_END[origin]})"
                   + (" · Forward model for 2018+ projects." if origin == pl.FORWARD else f" · block {pl.BLOCK_LABEL[origin]}.")
                   + " Unknown inputs are imputed with that model's fit-year medians.")
    else:
        st.info("Fill in the form and press **Score project**.")
        st.stop()

# ---- KPI tiles -------------------------------------------------------------------------------------------------------
B = proj["budget"]
origin = proj["origin"]
res = cm.residual_sets(origin)
p_be = pl.p_multiple([proj["yhat"]], [B], [proj["tier"]], res, 1 / s)[0]
profit = s * proj["R_med"] - B if np.isfinite(B) else np.nan
st.subheader(proj["title"])
k = st.columns(6)
k[0].metric("Median forecast", cm.money(proj["R_med"]), f"{proj['R_med'] / B:.2f}× budget" if np.isfinite(B) else None, delta_color="off", delta_arrow="off")
k[1].metric("80% interval", f"{cm.money(proj['R_lo'], 0)}–{cm.money(proj['R_hi'], 0)}")
k[2].metric("75% lower bound", cm.money(proj["R_q25"]))
k[3].metric("P(M ≥ 2)", cm.pct(proj["p_hit"]))
k[4].metric("P(break-even)", cm.pct(p_be), help=f"P(M ≥ 1/s = {1 / s:.1f}): chance revenue covers the break-even multiple.")
k[5].metric("Profit proxy", cm.money(profit), help="Studio-profit proxy s·R − B at the median forecast.")
st.caption(f"Budget {cm.money(B)} · tier **{proj['tier']}** · family **{proj['family']}** · archetype **{proj['archetype']}**"
           + (" · sequel" if proj.get("is_sequel") else ""))
st.caption("The forecast is the **calibrated median**: the log forecast plus the median error of this budget tier in the "
           "calibration years (no Duan smearing). Half of comparable past forecasts came in above it. "
           "The smeared mean overstated revenue by 1.4–3× on the held-out blocks (Evidence page), so it is not used.")

# ---- Charts ----------------------------------------------------------------------------------------------------------
c1, c2 = st.columns(2)
with c1:
    r = res.get(proj["tier"]) if proj["tier"] in res and len(res[proj["tier"]]) >= config.MIN_CONFORMAL_TIER_N else res["pooled"]
    if np.isfinite(B):
        mult = (np.exp(proj["yhat"] + r) - 1) / B
        fig = go.Figure(go.Histogram(x=np.log10(np.clip(mult, 1e-3, None)), nbinsx=30, marker_color=cm.BLUE, opacity=0.8,
                                     hovertemplate="multiple ≈ 10^%{x:.2f}<br>%{y} residuals<extra></extra>"))
        for v, lab, col, pos in [(1 / s, f"break-even {1 / s:.1f}×", cm.RED, "top right"), (2, "hit 2×", cm.TEXT2, "top left")]:
            fig.add_vline(x=np.log10(v), line=dict(color=col, dash="dot"), annotation_text=lab, annotation_position=pos,
                          annotation_font_color=cm.TEXT2)
        ticks = [0.01, 0.1, 0.5, 1, 2, 5, 10, 50]
        fig.update_xaxes(tickvals=np.log10(ticks), ticktext=[f"{t:g}×" for t in ticks], title="revenue multiple R/B (log)")
        fig.update_yaxes(title="calibration residuals")
        st.plotly_chart(cm.plotly_layout(fig, height=340, title="Plausible outcomes (forecast + past errors of this tier)"),
                        width="stretch")
        st.caption(f"{len(r)} calibration residuals of the {proj['tier']} tier (pooled if < 30). The share right of the red "
                   f"line is P(M ≥ 1/s).")
    else:
        st.info("Unknown budget: no multiple or break-even probability.")
with c2:
    if contrib is not None:
        c = contrib.drop("base_value", errors="ignore").astype(float)
        top = c.reindex(c.abs().sort_values(ascending=False).index[:8])
        rest = c.drop(top.index).sum()
        names = ["model average"] + list(top.index) + ["other features", "forecast (log)"]
        vals = [float(contrib.get("base_value", 0))] + list(top.values) + [rest, 0]
        fig = go.Figure(go.Waterfall(orientation="h", y=names, x=vals, measure=["absolute"] + ["relative"] * (len(top) + 1) + ["total"],
                                     increasing=dict(marker_color=cm.BLUE), decreasing=dict(marker_color=cm.RED),
                                     totals=dict(marker_color=cm.TEXT2), connector=dict(line=dict(color=cm.GRID))))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(title="log(1 + revenue), contribution")
        st.plotly_chart(cm.plotly_layout(fig, height=340, title="Why: SHAP drivers of the forecast"), width="stretch")
        st.caption("Exact TreeSHAP of the LightGBM model on the log scale. It describes the model, not causal effects.")
    else:
        st.caption(f"Top drivers: {proj.get('drivers', '—')}")

# ---- Similar films ---------------------------------------------------------------------------------------------------
st.subheader("Similar past films (same archetype, budget closest)")
t = d.get("train_films")
if t is not None and pd.notna(proj["cluster"]) and np.isfinite(B):
    col = f"cluster_{origin}"
    sim = t[(t[col] == proj["cluster"]) & (t.year <= cm.FIT_END[origin]) & (t.multiple_ok == 1) & (t.in_window == 1)].copy()
    sim["gap"] = (np.log(sim.budget_2017) - np.log(B)).abs()
    sim = sim.nsmallest(10, "gap")
    st.dataframe(pd.DataFrame({"title": sim.title, "year": sim.year.astype(int), "family": sim.family,
                               "budget": sim.budget_2017.map(cm.money), "revenue": sim.revenue_2017.map(cm.money),
                               "multiple": sim.multiple.map(lambda m: f"{m:.2f}×")}), hide_index=True, width="stretch")
    st.caption(f"Only films released ≤ {cm.FIT_END[origin]} (known to model {origin}). Median multiple of these 10: "
               f"{sim.multiple.median():.2f}×.")
else:
    st.caption("Not available for this project (unknown budget or archetype).")

# ---- Add to pool -----------------------------------------------------------------------------------------------------
if proj.get("hypothetical"):
    if not np.isfinite(B):
        st.caption("A project needs a budget to enter the slate planner.")
    elif st.button("➕ Add this project to the slate planner pool", type="primary"):
        st.session_state["hypotheticals"].append({k: v for k, v in proj.items() if k != "_contrib"})
        st.success(f"Added to the {proj['block']} pool. Open the Slate planner to see whether it enters the slate.")
if st.session_state["hypotheticals"]:
    with st.expander(f"Hand-entered projects in the pool ({len(st.session_state['hypotheticals'])})"):
        h = pd.DataFrame(st.session_state["hypotheticals"])
        st.dataframe(h[["title", "block", "family", "tier", "budget", "R_med", "p_hit"]], hide_index=True)
        if st.button("Clear hand-entered projects"):
            st.session_state["hypotheticals"] = []
            st.rerun()
