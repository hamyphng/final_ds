"""Page 3, design -> choice: one planning block, manager inputs, investment policy, three risk-stance slates, what-if, pick robustness."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # app/ (for `common`)
import common as cm  # noqa: E402
from src import config, planner as pl  # noqa: E402

cm.page_setup("Slate planner")
s, block = cm.sidebar_common()
d = cm.require_app_data()

POLICIES = {"mandatory": "Mandatory (spend ≥ 90% of budget)", "flexible": "Flexible (no spend floor)",
            "no_go_allowed": "No-go allowed (hurdles, may invest nothing)"}

# ---- Pool ------------------------------------------------------------------------------------------------------------
hyp = pd.DataFrame(st.session_state["hypotheticals"])
forward = st.sidebar.checkbox("Plan hand-entered 2018+ projects (Forward model E)",
                              disabled=hyp.empty or not (hyp.origin == pl.FORWARD).any())
origin = pl.FORWARD if forward else block
cand = d["candidates"]
pool = cand[cand.origin == origin].copy()
pool["hypothetical"] = False
if not hyp.empty:
    pool = pd.concat([pool, hyp[hyp.origin == origin].assign(hypothetical=True)], ignore_index=True)
pool = pool[pool.budget > 0].reset_index(drop=True)
if pool.empty:
    st.info("The pool is empty.")
    st.stop()
pool["p_breakeven"] = pl.p_multiple(pool.yhat, pool.budget, pool.tier, cm.residual_sets(origin), 1 / s)
pool["label"] = pool.title + " (" + pool.year.astype(int).astype(str) + ")" + np.where(pool.hypothetical, " ✎", "")
total = pool.budget.sum()

# ---- Manager inputs --------------------------------------------------------------------------------------------------
def apply_stance():
    st_ = config.RISK_STANCES[cm.STANCES[st.session_state["stance"]]] if st.session_state["stance"] in cm.STANCES else None
    if st_:
        st.session_state["w"], st.session_state["rho"], st.session_state["hmax"] = st_["w"], st_["rho"], st_["h_max"]


st.session_state.setdefault("stance", "Balanced")
if "w" not in st.session_state:
    apply_stance()
with st.sidebar:
    st.markdown("### Manager inputs")
    budget_m = st.number_input("Slate budget, 2017 $M", 10.0, float(np.ceil(total / 1e6)),
                               float(np.ceil(total / 1e6)) if forward else float(max(10, round(config.BUDGET_SHARE * total / 1e6, -1))),
                               step=50.0, help=f"Default = 20% of the pool's total budget ({cm.money(total)}); "
                                               "all of it for the hand-entered 2018+ pool.")
    st.selectbox("Risk stance", list(cm.STANCES) + ["Custom"], key="stance", on_change=apply_stance,
                 help="Sets w, the genre cap ρ and the tentpole cap Hmax (§10.2). Adjust any of them below.")
    w = st.slider("Risk weight w (0 = median forecast, 1 = 75% lower bound)", 0.0, 1.0, key="w", step=0.1)
    rho = st.slider("Genre cap ρ: max share of budget per family", 0.2, 1.0, key="rho", step=0.05)
    h_max = st.number_input("Tentpole cap Hmax: max High-tier films", 0, 20, key="hmax")
    use_rc = st.checkbox("Archetype cap ρc", False)
    rho_c = st.slider("ρc: max share of budget per archetype", 0.2, 1.0, 0.4, step=0.05, disabled=not use_rc) if use_rc else None
    policy = st.radio("Investment policy", list(POLICIES), format_func=POLICIES.get)
    p_min, hurdle = config.NO_GO_P_MIN, config.NO_GO_HURDLE
    if policy == "no_go_allowed":
        p_min = st.slider("p_min: each film needs P(M ≥ 1/s) ≥", 0.0, 1.0, config.NO_GO_P_MIN, 0.05)
        hurdle = st.slider("h: slate return on capital ≥", -0.5, 1.0, config.NO_GO_HURDLE, 0.05)
    lock_l = st.multiselect("Lock in (must be in the slate)", pool.label)
    excl_l = st.multiselect("Exclude", [x for x in pool.label if x not in lock_l])

lock = pool.label.isin(lock_l).to_numpy()
excl = pool.label.isin(excl_l).to_numpy()
inp = pl.PlanInputs(budget=budget_m * 1e6, w=w, s=s, rho=rho, h_max=int(h_max), rho_c=rho_c, policy=policy, p_min=p_min, hurdle=hurdle)
PC = ["budget", "R_med", "R_q25", "family", "tier", "cluster", "p_breakeven"]


@st.cache_data(show_spinner=False, max_entries=500)
def run(pool_: pd.DataFrame, inp_: tuple, lock_: tuple, excl_: tuple):
    r = pl.plan(pool_, pl.PlanInputs(*inp_), np.array(lock_, bool), np.array(excl_, bool))
    return r.slate.selected, r.slate.status, r.no_go, r.message, r.value, r.eligible


def as_tuple(i: pl.PlanInputs) -> tuple:
    return (i.budget, i.w, i.s, i.rho, i.h_max, i.rho_c, i.policy, i.p_min, i.hurdle)


def totals(sel):
    b = pool.budget.to_numpy()
    spend = b[sel].sum()
    exp_p = (s * pool.R_med.to_numpy() - b)[sel].sum()
    con_p = (s * pool.R_q25.to_numpy() - b)[sel].sum()
    rw = (s * (pl.risk_weighted_revenue(pool.R_med, pool.R_q25, w)) - b)[sel].sum()
    return spend, exp_p, con_p, rw


pc = pool[PC]
with st.spinner("Solving the slate…"):
    sel, status, no_go, msg, value, eligible = run(pc, as_tuple(inp), tuple(lock), tuple(excl))

# ---- Header and KPIs -------------------------------------------------------------------------------------------------
cm.kicker("03 · Design → Choice · D4–D10")
st.title("Slate planner")
st.caption(f"Pool: {len(pool)} candidates released {pl.BLOCK_LABEL.get(origin, '2018+')} "
           f"with a credible budget, scored by model {origin} (fit ≤ {cm.FIT_END[origin]}). Candidates are treated as "
           "hypothetical pitches; no realized outcome is shown. ✎ = hand-entered.")
if status == "infeasible":
    st.error("No slate satisfies these constraints (locks and caps conflict). Relax a cap or remove a lock.")
    st.stop()
if status == "floor_relaxed":
    st.warning("The 90% spend floor could not be met under the caps; the floor dropped to the largest feasible spend.")
if no_go:
    st.error(f"**No-go.** {msg}")
    close = pool.assign(gap=np.maximum(p_min - pool.p_breakeven, 0)).sort_values(["gap", "p_breakeven"], ascending=[True, False]).head(8)
    st.dataframe(close[["label", "family", "tier", "budget", "R_med", "p_breakeven"]].rename(columns={"label": "closest to passing"}),
                 hide_index=True, width="stretch",
                 column_config={"budget": st.column_config.NumberColumn("budget ($)", format="compact"), "R_med": st.column_config.NumberColumn("median forecast ($)", format="compact"),
                                "p_breakeven": st.column_config.ProgressColumn("P(M ≥ 1/s)", min_value=0, max_value=1, format="%.2f")})
    st.stop()

spend, exp_p, con_p, rw = totals(sel)
if sel.sum() == 0:
    st.info("No film fits within this budget and these constraints. Raise the budget or relax a cap.")
k = st.columns(6)
k[0].metric("Films in slate", int(sel.sum()))
k[1].metric("Spend", cm.money(spend), f"{cm.money(inp.budget - spend)} unspent", delta_color="off", delta_arrow="off")
k[2].metric("Profit proxy (median forecast)", cm.money(exp_p), f"ROC {exp_p / spend:.0%}" if spend else None, delta_color="off", delta_arrow="off")
k[3].metric("Conservative-bound profit", cm.money(con_p), f"ROC {con_p / spend:.0%}" if spend else None, delta_color="off", delta_arrow="off")
k[4].metric("Films with P(M ≥ 1/s) ≥ 50%", f"{(pool.p_breakeven[sel] >= 0.5).sum()} / {sel.sum()}")
fam_share = pool[sel].groupby("family").budget.sum() / spend if spend else pd.Series(dtype=float)
k[5].metric("Largest family share", cm.pct(fam_share.max()) if len(fam_share) else "—",
            fam_share.idxmax() if len(fam_share) else None, delta_color="off", delta_arrow="off")
neg = sel & (value < 0)
if policy == "mandatory" and neg.any():
    st.warning(f"{neg.sum()} film(s) in this slate have a negative risk-weighted forecast profit; they are there only to reach "
               "the 90% spend floor. Consider the Flexible policy if capital can be held back.")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Recommended slate", "Three risk stances", "What-if", "Pick robustness", "Decision log"])

# ---- Tab 1: slate ----------------------------------------------------------------------------------------------------
with tab1:
    sl = pool[sel].assign(value=value[sel]).sort_values("value", ascending=False)
    st.dataframe(sl[["label", "family", "tier", "archetype", "budget", "R_med", "R_lo", "R_hi", "p_breakeven", "value", "drivers"]],
                 hide_index=True, width="stretch", column_config={
                     "label": "project", "budget": st.column_config.NumberColumn("budget ($)", format="compact"),
                     "R_med": st.column_config.NumberColumn("median forecast ($)", format="compact"),
                     "R_lo": st.column_config.NumberColumn("80% low ($)", format="compact"),
                     "R_hi": st.column_config.NumberColumn("80% high ($)", format="compact"),
                     "p_breakeven": st.column_config.ProgressColumn("P(M ≥ 1/s)", min_value=0, max_value=1, format="%.2f"),
                     "value": st.column_config.NumberColumn("risk-weighted profit ($)", format="compact"),
                     "drivers": "top SHAP drivers (log)"})
    c1, c2 = st.columns(2)
    with c1:
        mix = pool[sel].groupby("family").budget.sum().reindex(sorted(pool.family.unique())).fillna(0) / inp.budget
        fig = go.Figure(go.Bar(x=mix.values, y=mix.index, orientation="h", marker_color=cm.BLUE,
                               text=[cm.pct(v) for v in mix.values], textposition="outside"))
        fig.add_vline(x=rho, line=dict(color=cm.RED, dash="dot"), annotation_text=f"cap ρ = {rho:.0%}", annotation_font_color=cm.TEXT2)
        fig.update_xaxes(tickformat=".0%", title="share of slate budget")
        st.plotly_chart(cm.plotly_layout(fig, height=300, title="Spend by genre family vs cap"), width="stretch")
    with c2:
        mix = pool[sel].groupby("archetype").budget.sum() / inp.budget
        tiers = pool[sel].tier.value_counts().reindex(["Low", "Mid", "High"]).fillna(0)
        fig = go.Figure(go.Bar(x=mix.values, y=mix.index, orientation="h", marker_color=cm.BLUE,
                               text=[cm.pct(v) for v in mix.values], textposition="outside"))
        if rho_c:
            fig.add_vline(x=rho_c, line=dict(color=cm.RED, dash="dot"), annotation_text=f"ρc = {rho_c:.0%}")
        fig.update_xaxes(tickformat=".0%", title="share of slate budget")
        st.plotly_chart(cm.plotly_layout(fig, height=300, title=f"Spend by archetype · tiers: {int(tiers['Low'])} Low, "
                                                                 f"{int(tiers['Mid'])} Mid, {int(tiers['High'])} High (cap {h_max})"),
                        width="stretch")

    # cost of the committee's constraints (D6, D8)
    st.markdown("**What the constraints cost (risk-weighted forecast profit given up)**")
    base_rw = rw
    rows = []
    if lock.any() or excl.any():
        s2, *_ = run(pc, as_tuple(inp), tuple(np.zeros(len(pool), bool)), tuple(np.zeros(len(pool), bool)))
        rows.append(("Your lock-ins and exclusions", totals(s2)[3] - base_rw))
    free = pl.PlanInputs(**{**inp.__dict__, "rho": None, "h_max": None, "rho_c": None})
    s3, *_ = run(pc, as_tuple(free), tuple(lock), tuple(excl))
    rows.append(("Genre, tentpole and archetype caps", totals(s3)[3] - base_rw))
    if policy == "mandatory":
        flex = pl.PlanInputs(**{**inp.__dict__, "policy": "flexible"})
        s4, *_ = run(pc, as_tuple(flex), tuple(lock), tuple(excl))
        rows.append(("90% spend floor", totals(s4)[3] - base_rw))
    st.dataframe(pd.DataFrame(rows, columns=["constraint", "profit given up"]).assign(**{"profit given up": lambda x: x["profit given up"].map(cm.money)}),
                 hide_index=True)

# ---- Tab 2: risk stances ---------------------------------------------------------------------------------------------
with tab2:
    st.caption("Each stance uses its own w, ρ and Hmax (§10.2), with your budget, s, policy, archetype cap and locks.")
    res = {}
    for name, key in cm.STANCES.items():
        st_ = config.RISK_STANCES[key]
        i2 = pl.PlanInputs(**{**inp.__dict__, "w": st_["w"], "rho": st_["rho"], "h_max": st_["h_max"]})
        out = run(pc, as_tuple(i2), tuple(lock), tuple(excl))
        res[name] = out
    rows = []
    for name, (sel_, status_, ng, *_r) in res.items():
        sp, ep, cp, _ = totals(sel_)
        rows.append({"stance": name, "films": int(sel_.sum()), "spend": cm.money(sp), "profit (median)": cm.money(ep),
                     "conservative profit": cm.money(cp), "largest family share": cm.pct((pool[sel_].groupby("family").budget.sum() / sp).max()) if sp else "—",
                     "High-tier films": int((pool.tier[sel_] == "High").sum()), "no-go": "yes" if ng else ""})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    names = list(res)
    ov = pd.DataFrame([[int((res[a][0] & res[b][0]).sum()) for b in names] for a in names], index=names, columns=names)
    c1, c2 = st.columns([1, 2])
    c1.markdown("**Films in common**")
    c1.dataframe(ov)
    inall = res[names[0]][0] & res[names[1]][0] & res[names[2]][0]
    c2.markdown(f"**In all three slates ({inall.sum()}):** " + (", ".join(pool.label[inall]) or "none"))

    # efficient frontier over w
    pts = []
    for wv in np.round(np.linspace(0, 1, 11), 1):
        i3 = pl.PlanInputs(**{**inp.__dict__, "w": float(wv)})
        sel_ = run(pc, as_tuple(i3), tuple(lock), tuple(excl))[0]
        _, ep, cp, _ = totals(sel_)
        pts.append((wv, ep, cp))
    f = pd.DataFrame(pts, columns=["w", "expected", "conservative"])
    fig = go.Figure(go.Scatter(x=f.conservative, y=f.expected, mode="lines+markers+text", text=[f"w={v:g}" for v in f.w],
                               textposition="top center", line=dict(color=cm.BLUE, width=2), textfont=dict(size=9, color=cm.TEXT2)))
    fig.add_trace(go.Scatter(x=[con_p], y=[exp_p], mode="markers", marker=dict(size=14, color=cm.ORANGE, symbol="star"), name="current"))
    fig.update_xaxes(title="conservative-bound profit (75% lower bound)")
    fig.update_yaxes(title="profit (median forecast)")
    st.plotly_chart(cm.plotly_layout(fig, height=360, title="Trade-off: median vs conservative profit as w goes 0 → 1", showlegend=False),
                    width="stretch")

# ---- Tab 3: what-if --------------------------------------------------------------------------------------------------
with tab3:
    st.caption("Decisions D5 and D10: how the recommended slate's forecast profit moves with studio share and budget.")
    c1, c2 = st.columns(2)
    rows = []
    for sv in [0.35, 0.40, 0.45, 0.50, 0.55, 0.60]:
        pool_s = pc.assign(p_breakeven=pl.p_multiple(pool.yhat, pool.budget, pool.tier, cm.residual_sets(origin), 1 / sv))
        i4 = pl.PlanInputs(**{**inp.__dict__, "s": sv})
        sel_, _, ng, *_ = run(pool_s, as_tuple(i4), tuple(lock), tuple(excl))
        b = pool.budget.to_numpy()
        rows.append((sv, 0 if ng else (sv * pool.R_med.to_numpy() - b)[sel_].sum(), 0 if ng else (sv * pool.R_q25.to_numpy() - b)[sel_].sum(), int(sel_.sum()) if not ng else 0))
    g = pd.DataFrame(rows, columns=["s", "median", "conservative", "films"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=g.s, y=g["median"], name="median", line=dict(color=cm.BLUE, width=2), mode="lines+markers"))
    fig.add_trace(go.Scatter(x=g.s, y=g.conservative, name="conservative", line=dict(color=cm.ORANGE, width=2), mode="lines+markers"))
    fig.add_vline(x=s, line=dict(color=cm.MUTED, dash="dot"))
    fig.add_hline(y=0, line=dict(color=cm.TEXT2, width=1))
    fig.update_xaxes(title="studio share s")
    c1.plotly_chart(cm.plotly_layout(fig, height=320, title="Slate profit vs studio share (re-solved at each s)"), width="stretch")
    rows = []
    for share in [0.10, 0.15, 0.20, 0.25, 0.30]:
        i5 = pl.PlanInputs(**{**inp.__dict__, "budget": share * total})
        sel_, _, ng, *_ = run(pc, as_tuple(i5), tuple(lock), tuple(excl))
        sp, ep, cp, _ = totals(sel_)
        rows.append((share, share * total, 0 if ng else ep, 0 if ng else cp, 0 if ng else ep / sp if sp else 0))
    g = pd.DataFrame(rows, columns=["share", "budget", "median", "conservative", "roc"])
    fig = go.Figure()
    fig.add_trace(go.Bar(x=[cm.money(v, 0) for v in g.budget], y=g["median"], name="median", marker_color=cm.BLUE))
    fig.add_trace(go.Bar(x=[cm.money(v, 0) for v in g.budget], y=g.conservative, name="conservative", marker_color=cm.ORANGE))
    fig.update_xaxes(title="slate budget (10–30% of the pool)")
    c2.plotly_chart(cm.plotly_layout(fig, height=320, title="Slate profit vs budget", barmode="group"), width="stretch")
    st.dataframe(g.assign(share=g.share.map(cm.pct), budget=g.budget.map(cm.money), median=g["median"].map(cm.money),
                          conservative=g.conservative.map(cm.money), roc=g.roc.map(cm.pct)).rename(columns={"roc": "ROC (median)"}),
                 hide_index=True)

# ---- Tab 4: pick robustness ------------------------------------------------------------------------------------------
with tab4:
    st.caption("Share of re-solves on random 80% subsamples of the pool (budget scaled) that pick each film. "
               "High = robust pick; low = marginal pick that depends on which other projects are available.")
    n_res = st.select_slider("Re-solves", [25, 50, 100, 200], value=50)
    if st.button("Compute pick robustness"):
        @st.cache_data(show_spinner=False)
        def robust(pool_, inp_, lock_, excl_, n_):
            return pl.pick_robustness(pool_, pl.PlanInputs(*inp_), np.array(lock_), np.array(excl_), n=n_)
        with st.spinner(f"{n_res} re-solves…"):
            share = robust(pc, as_tuple(inp), tuple(lock), tuple(excl), n_res)
        rb = pool.assign(robustness=share, in_slate=sel)
        rb = rb[(rb.robustness > 0) | rb.in_slate].sort_values("robustness", ascending=False)
        fig = go.Figure(go.Bar(x=rb.robustness, y=rb.label, orientation="h",
                               marker_color=np.where(rb.in_slate, cm.BLUE, cm.MUTED)))
        fig.add_vline(x=0.5, line=dict(color=cm.TEXT2, dash="dot"))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(tickformat=".0%", range=[0, 1])
        st.plotly_chart(cm.plotly_layout(fig, height=max(300, 22 * len(rb)), title="Pick robustness (blue = in the current slate)"),
                        width="stretch")

# ---- Tab 5: decision log ---------------------------------------------------------------------------------------------
with tab5:
    st.caption("Decision D7. Record the options the committee tried and the one it chose, with the reasons the model "
               "cannot see (talent relationships, franchise strategy, brand). Kept for this browser session; download to keep.")
    note = st.text_area("Note / rationale")
    c1, c2 = st.columns(2)
    entry = {"time": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"), "block": pl.BLOCK_LABEL.get(origin, "2018+"),
             "budget": cm.money(inp.budget), "stance": st.session_state["stance"], "w": w, "s": s, "rho": rho, "h_max": int(h_max),
             "rho_c": rho_c, "policy": policy, "films": int(sel.sum()), "spend": cm.money(spend), "profit (median)": cm.money(exp_p),
             "conservative profit": cm.money(con_p), "slate": " | ".join(pool.label[sel]), "locks": " | ".join(lock_l),
             "excludes": " | ".join(excl_l), "note": note}
    if c1.button("Save as option"):
        st.session_state["decision_log"].append(entry | {"status": "option"})
    if c2.button("Choose this slate", type="primary"):
        st.session_state["decision_log"].append(entry | {"status": "CHOSEN"})
    if st.session_state["decision_log"]:
        log = pd.DataFrame(st.session_state["decision_log"])
        st.dataframe(log, hide_index=True, width="stretch")
        st.download_button("Download decision log (CSV)", log.to_csv(index=False).encode("utf-8"), "decision_log.csv", "text/csv")
