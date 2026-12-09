"""Page 4, review: retrospective replay (Steps 6-7) per block and scenario, permutation p-values, subsampling intervals, coverage."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # app/ (for `common`)
import common as cm  # noqa: E402
from src import config  # noqa: E402

cm.page_setup("Evidence")
cm.sidebar_common(show_block=False)

MODEL_NAME = {"benchmark": "Historical benchmark", "budget_only": "Budget-only", "ridge": "Ridge", "lgbm": "LightGBM (main)"}
MODEL_COLOR = {"benchmark": cm.MUTED, "budget_only": cm.TEXT2, "ridge": cm.GREEN, "lgbm": cm.BLUE}
BLOCKS = ["2010–11", "2012–13", "2014–15", "2016–17"]

cm.kicker("04 · Review · D11 how far to trust the forecasts")
st.title("Evidence: how far can the forecasts be trusted?")
st.caption("Every number comes from 4 held-out two-year blocks (2010–2017): at each block the "
           "model was fit and calibrated only on earlier years. Results are shown block by block, because 4 blocks are "
           "4 independent checks and pooling films does not add independent years.")

tab1, tab2, tab3 = st.tabs(["Forecast accuracy", "Intervals and probabilities", "Retrospective slate ranking"])

# ---- Tab 1: accuracy -------------------------------------------------------------------------------------------------
with tab1:
    acc = cm.result("step5_accuracy")
    paired = cm.result("step5_paired")
    if acc is None:
        st.info("artifacts/results/step5_accuracy.csv not found.")
    else:
        pooled = acc[acc.block == "pooled"].set_index("model")
        k = st.columns(4)
        for col, m in zip(k, ["lgbm", "budget_only", "benchmark", "ridge"]):
            if m in pooled.index:
                col.metric(f"{MODEL_NAME[m]} · RMSLE", f"{pooled.loc[m, 'rmsle']:.2f}", f"Spearman {pooled.loc[m, 'spearman']:.2f}", delta_color="off", delta_arrow="off")
        c1, c2 = st.columns(2)
        b = acc[acc.block != "pooled"]
        for col, metric, title in [(c1, "rmsle", "RMSLE per block (lower is better)"), (c2, "spearman", "Spearman ρ per block (higher is better)")]:
            fig = go.Figure()
            for m in ["benchmark", "budget_only", "ridge", "lgbm"]:
                x = b[b.model == m]
                fig.add_trace(go.Scatter(x=x.block, y=x[metric], name=MODEL_NAME[m], mode="lines+markers",
                                         line=dict(color=MODEL_COLOR[m], width=3 if m == "lgbm" else 1.5)))
            col.plotly_chart(cm.plotly_layout(fig, height=320, title=title), width="stretch")
        if paired is not None:
            st.markdown("**Paired comparison, same films (negative Δ RMSLE = LightGBM better)**")
            p = paired.pivot(index="comparison", columns="block", values="Δ RMSLE")[BLOCKS + ["pooled"]]
            sign = (p[BLOCKS] < 0).sum(axis=1).map(lambda n: f"better in {n} of 4")
            st.dataframe(p.round(3).assign(consistency=sign), width="stretch")
        tier = cm.result("step5_accuracy_by_tier")
        if tier is not None:
            with st.expander("Accuracy by budget tier"):
                st.dataframe(tier.pivot(index="model", columns="tier", values="rmsle").rename(index=MODEL_NAME).round(2),
                             width="stretch")
                st.caption("Low-budget and unknown-budget films are much harder to forecast; High-tier forecasts are the tightest.")
        dc = cm.result("step5_dollar_calibration")
        if dc is not None:
            with st.expander("Dollar calibration of the smeared mean forecast (actual total ÷ forecast total; 1 = calibrated)"):
                st.dataframe(dc.pivot(index="model", columns="block", values="ratio_actual_to_forecast").rename(index=MODEL_NAME).round(2),
                             width="stretch")
                st.caption("Below 1 means the Duan-smeared mean forecast overstates total revenue in that block (by 1.4–3× for "
                           "LightGBM). This is why the forecast explorer and the slate planner use the **calibrated median forecast** "
                           "(no smearing): it sits inside the 80% interval and does not inflate the profit proxy.")

# ---- Tab 2: intervals ------------------------------------------------------------------------------------------------
with tab2:
    cov = cm.result("step5_coverage")
    if cov is not None:
        cov = cov.rename(columns={cov.columns[1]: "group"})
        c1, c2 = st.columns(2)
        for col, metric, nominal, title in [(c1, "coverage_80", 0.80, "80% interval: share of films inside"),
                                            (c2, "coverage_lb75", 0.75, "75% lower bound: share of films above")]:
            fig = go.Figure()
            for m in ["benchmark", "budget_only", "lgbm"]:
                x = cov[(cov.model == m) & cov.group.isin(BLOCKS)]
                fig.add_trace(go.Bar(x=x.group, y=x[metric], name=MODEL_NAME[m], marker_color=MODEL_COLOR[m]))
            fig.add_hline(y=nominal, line=dict(color=cm.RED, dash="dot"), annotation_text=f"nominal {nominal:.0%}")
            fig.update_yaxes(tickformat=".0%", range=[0.5, 1])
            col.plotly_chart(cm.plotly_layout(fig, height=320, title=title, barmode="group"), width="stretch")
        lg = cov[(cov.model == "lgbm")].set_index("group")
        st.caption(f"LightGBM pooled: 80% interval covers {lg.loc['pooled', 'coverage_80']:.0%}, the 75% lower bound holds for "
                   f"{lg.loc['pooled', 'coverage_lb75']:.0%}; median interval width ×{lg.loc['pooled', 'median_width_factor']:.0f} "
                   "(revenue is very uncertain for a single film).")
    brier = cm.result("step5_brier")
    if brier is not None:
        st.markdown("**P(M ≥ 2): Brier skill vs the historical cell hit rate (> 0 = better than the rule of thumb)**")
        st.dataframe(brier.pivot(index="model", columns="block", values="brier_skill_vs_cell").rename(index=MODEL_NAME).round(3),
                     width="stretch")
    d = cm.app_data()
    if d is not None and "reliability" in d:
        r = d["reliability"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=cm.MUTED, dash="dot"), name="perfect"))
        fig.add_trace(go.Scatter(x=r.mean_p, y=r.observed, mode="markers+lines", marker=dict(size=np.sqrt(r.n) * 2, color=cm.BLUE),
                                 text=r.n, hovertemplate="predicted %{x:.0%}<br>observed %{y:.0%}<br>n=%{text}<extra></extra>", name="LightGBM"))
        fig.update_xaxes(title="predicted P(M ≥ 2)", tickformat=".0%", range=[0, 1])
        fig.update_yaxes(title="observed hit rate", tickformat=".0%", range=[0, 1])
        st.plotly_chart(cm.plotly_layout(fig, height=360, title="Reliability of P(M ≥ 2), 4 blocks pooled (marker ∝ √n)"),
                        width="stretch")

# ---- Tab 3: slate ranking --------------------------------------------------------------------------------------------
with tab3:
    st.warning("**Retrospective slate ranking, not green-light evidence.** The pool in each block is films that were "
               "actually made and released; each strategy ranks them with its forecast, a budget-constrained slate is "
               "formed, and the slate is scored with actual revenue. It tests the decision value of the ranking only.")
    d = cm.app_data()
    if d is None or "replay" not in d:
        st.info("Needs the per-film data (Home page).")
        st.stop()
    rep = d["replay"]
    meta = d.get("meta", {}).get("replay", {})
    st.caption(f"Budget = {meta.get('budget_share', 0.2):.0%} of each block's pool, s = {meta.get('studio_share', 0.5)}, "
               f"90% spend floor, ρ = {config.GENRE_CAP}, Hmax = {config.TENTPOLE_CAP}. S1 averages {meta.get('random_draws', '?')} random "
               f"feasible slates; the S4 p-value uses {meta.get('permutations', '?')} permutations (the Step 6 notebook uses 1,000).")
    piv = rep.pivot(index="block", columns="strategy", values="profit")
    budget = rep.groupby("block").budget.first()
    comps = [("S4 Main model", "S1 Random"), ("S4 Main model", "S2 Historical cell"), ("S4 Main model", "S3 Budget-only"),
             ("S5 Main, conservative", "S4 Main model")]
    delta = pd.DataFrame({f"{a.split()[0]} − {b.split()[0]}": (piv[a] - piv[b]) / budget for a, b in comps})
    k = st.columns(len(delta.columns))
    for col, c in zip(k, delta.columns):
        col.metric(f"Δ profit / budget, {c}", f"{delta[c].mean():+.1%} avg", f"positive in {(delta[c] > 0).sum()} of {len(delta)} blocks",
                   delta_color="off", delta_arrow="off")
    fig = go.Figure()
    for i, c in enumerate(delta.columns):
        fig.add_trace(go.Bar(x=delta.index, y=delta[c], name=c, marker_color=cm.CATEGORICAL[i]))
    fig.add_hline(y=0, line=dict(color=cm.TEXT2, width=1))
    fig.update_yaxes(tickformat=".0%", title="realized profit difference ÷ slate budget")
    st.plotly_chart(cm.plotly_layout(fig, height=360, title="Realized profit difference against baselines, per block", barmode="group"),
                    width="stretch")

    s4 = rep[rep.strategy == "S4 Main model"].set_index("block")
    if "perm_p" in s4:
        st.markdown("**Permutation test for S4 (one-sided, H0: no ranking skill)**: " +
                    " · ".join(f"{b}: p = {p:.3f}" for b, p in s4.perm_p.items()))

    st.markdown("**Ranking quality on the whole pool** (does not depend on the optimizer)")
    rk = d.get("ranking")
    if rk is not None:
        m = st.radio("Metric", ["precision@20%", "ndcg@20%", "precision@10", "spearman"], horizontal=True)
        st.dataframe(rk.pivot(index="strategy", columns="block", values=m).round(3), width="stretch")

    st.markdown("**Risk-stance scenarios replayed** (each scenario the planner offers has its own track record)")
    sc_ = rep[rep.strategy.str.contains("w =")]
    t = sc_.pivot(index="strategy", columns="block", values="profit") / budget
    st.dataframe(t.map(lambda v: f"{v:+.1%}"), width="stretch")
    st.caption("Realized profit proxy ÷ slate budget.")

    with st.expander("All strategies, slate descriptives"):
        show = rep[["block", "strategy", "n_films", "spend", "profit", "hit_rate", "multiple", "worst_film", "status"]].copy()
        for c in ["spend", "profit", "worst_film"]:
            show[c] = show[c].map(cm.money)
        show["hit_rate"] = show.hit_rate.map(cm.pct)
        show["multiple"] = show.multiple.map(lambda v: f"{v:.2f}×" if np.isfinite(v) else "—")
        st.dataframe(show, hide_index=True, width="stretch")
        tot = piv.sum()
        if {"S0 Hindsight oracle", "S1 Random", "S4 Main model"} <= set(tot.index):
            num, den = tot["S4 Main model"] - tot["S1 Random"], tot["S0 Hindsight oracle"] - tot["S1 Random"]
            st.caption(f"Secondary (unstable, never a headline): oracle-captured for S4, pooled = {num / den:.1%} "
                       f"(numerator {cm.money(num)}, denominator {cm.money(den)}).")
