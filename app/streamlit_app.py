"""DSS dashboard (Step 8): who to invite to 1-1 academic support, based on P(poor semester-2 performance).

Reads saved results only; never retrains.
Run:  streamlit run app/streamlit_app.py
Needs notebooks/student_support_dss.ipynb to have run (it writes everything the app reads into results/).
Visual style: green rail + dark-green KPI tiles + white cards (theme colours in .streamlit/config.toml).
"""
import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Student advising prioritisation", layout="wide", initial_sidebar_state="collapsed")

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SCORED, PARAMS = RES / "scored_students_test.csv", RES / "decision_params.json"
UNITS, TARGET, P = "Curricular units 1st sem (enrolled)", "low_perf_2", "p_poor"
SEM1_COLS = [f"Curricular units 1st sem ({c})"
             for c in ("credited", "enrolled", "evaluations", "approved", "grade", "without evaluations")]
POOL_CUT = 0.5  # semester-1 pass rate below this -> recovery pool (same as the notebook)
INVITED = "1-1 support"


# The rules the dashboard re-applies live (K, split and filters). Same logic as Sections 3 and 6
# of notebooks/student_support_dss.ipynb; an app cannot import a notebook, so they are repeated here.
def academic_group(df):
    """Good (pass_rate_1 >= 0.8), Medium (0.4-0.8), Weak (< 0.4 or no exam taken)."""
    weak = (df["pass_rate_1"] < 0.4) | (df["no_eval_1"] == 1)
    return pd.Series(np.select([weak, df["pass_rate_1"] >= 0.8], ["Weak", "Good"], "Medium"), index=df.index)


def assign_actions(students, k, threshold, value_cut, recovery_share=0.7, rank_by="priority"):
    """Rank by P x units or by P, invite K students, give everyone else a matrix action.

    recovery_share: share of K for the recovery pool (pass_rate_1 < POOL_CUT); None = one single ranking.
    """
    out = students.copy()
    out["priority"] = out[P] * out[UNITS].astype(float)
    out["pool"] = np.where(out["pass_rate_1"] < POOL_CUT, "Recovery", "Prevention")
    sort_col = "priority" if rank_by == "priority" else P
    out = out.sort_values(sort_col, ascending=False, kind="mergesort").reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1)
    out["pool_rank"] = out.groupby("pool").cumcount() + 1
    k = min(k, len(out))
    if recovery_share is None:
        invited = out["rank"] <= k
    else:
        n_pool = out["pool"].value_counts()
        n_prev = min(k - min(round(k * recovery_share), n_pool.get("Recovery", 0)), n_pool.get("Prevention", 0))
        n_rec = k - n_prev
        invited = (((out["pool"] == "Recovery") & (out["pool_rank"] <= n_rec))
                   | ((out["pool"] == "Prevention") & (out["pool_rank"] <= n_prev)))
    high_risk, high_value = out[P] >= threshold, out[UNITS] >= value_cut
    out["action"] = np.select([invited, high_risk & high_value, high_risk, high_value],
                              [INVITED, "Waitlist for 1-1", "Group support", "Reminder / workshop"],
                              default="No action")
    return out  # support_type does not depend on K and is already in the saved file

# Design tokens
GREEN, GREEN_DARK, RED, MUTED, TEXT, BORDER = "#22c55e", "#2c5f4e", "#ef4444", "#6b7280", "#1a1a1a", "#e5e7eb"
GREENS = ["#16a34a", "#22c55e", "#15803d", "#052e16", "#166534", "#14532d"]  # donut segments, in fixed order
FONT = "ui-sans-serif, system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif"

CSS = f"""
<style>
.stApp, .stApp p, .stApp label, .stApp input, .stApp div, .stApp span:not([data-testid="stIconMaterial"]) {{ font-family: {FONT}; }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {{ display: none; }}
.block-container {{ padding: 1.5rem 1.5rem 2rem 1.5rem; max-width: 100%; }}

/* Navigation rail */
.st-key-rail {{ position: sticky; top: 1.5rem; width: 80px !important; min-height: calc(100vh - 3rem);
  background: linear-gradient(180deg, #2c5f4e 0%, #2c5f4e 50%, #3a6b5a 100%); border-radius: 24px;
  border: 1px solid rgba(58,107,90,.2); box-shadow: 0 25px 50px -12px rgba(0,0,0,.25);
  padding: 20px 0; align-items: center; gap: 14px; }}
.st-key-rail > div, .st-key-rail [data-testid="stButton"], .st-key-rail [data-testid="stTooltipHoverTarget"] {{
  display: flex; justify-content: center; width: 100% !important; margin: 0; }}
.st-key-rail > div:last-child {{ margin-top: auto; }}  /* avatar at the bottom */
.st-key-rail button {{ width: 48px; height: 48px; min-height: 48px; border-radius: 9999px; padding: 0; border: none;
  background: linear-gradient(135deg, #3a6b5a, rgba(58,107,90,.8)); color: #fff; transition: all .3s; }}
.st-key-rail button:hover {{ transform: scale(1.1); background: linear-gradient(135deg, rgba(123,220,147,.8), rgba(123,220,147,.6)); color: #fff; }}
.st-key-rail button[kind="primary"], .st-key-rail [data-testid="stBaseButton-primary"] {{
  background: linear-gradient(135deg, #7bdc93, rgba(123,220,147,.8)); color: #2c5f4e;
  box-shadow: 0 10px 15px -3px rgba(123,220,147,.3); transform: scale(1.05); }}
.rail-logo, .rail-avatar {{ width: 48px; height: 48px; border-radius: 9999px; display: flex; align-items: center;
  justify-content: center; background: linear-gradient(135deg, #7bdc93, rgba(123,220,147,.8)); color: #2c5f4e;
  box-shadow: 0 10px 15px -3px rgba(0,0,0,.1); margin: 0 auto; font-weight: 600; }}
.rail-logo {{ margin-bottom: 18px; }}

/* Header */
.hello h1 {{ font-size: 1.5rem; font-weight: 600; color: {TEXT}; margin: 0; padding: 0; }}
.hello p {{ color: {MUTED}; margin: .25rem 0 1rem 0; }}
.status-pill {{ float: right; display: inline-flex; align-items: center; gap: .5rem; background: #dcfce7; color: #166534;
  border: 1px solid #bbf7d0; border-radius: 8px; padding: .35rem .75rem; font-size: .75rem; font-weight: 500; }}
.status-pill .dot {{ width: 8px; height: 8px; border-radius: 9999px; background: {GREEN}; }}

/* Cards and filter bar */
[class*="st-key-card"], [data-testid="stForm"] {{ background: #fff; border: 1px solid {BORDER}; border-radius: 14px;
  box-shadow: 0 1px 3px rgba(0,0,0,.06); padding: 24px; }}
[data-testid="stForm"] {{ padding: 16px 20px; }}
[data-testid="stFormSubmitButton"] button {{ background: {GREEN}; border-color: {GREEN}; color: #fff; height: 44px;
  padding: 0 24px; font-weight: 500; box-shadow: 0 1px 2px rgba(0,0,0,.05); }}
[data-testid="stFormSubmitButton"] button:hover {{ background: rgba(34,197,94,.9); border-color: {GREEN}; color: #fff; }}
.card-title {{ font-size: 1.05rem; font-weight: 600; color: {TEXT}; margin: 0; }}
.card-sub {{ font-size: .8rem; color: {MUTED}; margin: .2rem 0 .75rem 0; }}

/* KPI tiles */
.kpi {{ background: linear-gradient(135deg, #2c5f4e 0%, #2c5f4e 50%, #3a6b5a 100%); border: 1px solid rgba(58,107,90,.3);
  border-radius: 14px; box-shadow: 0 10px 15px -3px rgba(0,0,0,.1); padding: 20px 24px; color: #fff;
  transition: transform .3s; height: 100%; }}
.kpi:hover {{ transform: scale(1.02); }}
.kpi-top, .kpi-bottom {{ display: flex; justify-content: space-between; align-items: center; }}
.kpi-label {{ font-size: .85rem; font-weight: 500; text-transform: uppercase; }}
.badge {{ font-size: .72rem; font-weight: 500; padding: .1rem .5rem; border-radius: 6px;
  background: linear-gradient(90deg, #7bdc93, rgba(123,220,147,.8)); color: #2c5f4e; }}
.badge.alert {{ background: #fecaca; color: #991b1b; }}
.kpi-value {{ font-size: 1.5rem; font-weight: 700; margin: 1rem 0 .6rem 0; }}
.kpi-unit {{ font-size: .85rem; font-weight: 400; opacity: .7; margin-left: .25rem; }}
.kpi-bottom {{ font-size: .75rem; }}
.kpi-bottom .cap {{ opacity: .7; }}
.trend.up {{ color: #7bdc93; }} .trend.down {{ color: #fca5a5; }}

/* Stat row and status list */
.stats {{ display: flex; justify-content: space-around; text-align: center; margin: .25rem 0 .75rem 0; }}
.stats .v {{ font-size: 1.15rem; font-weight: 700; color: {TEXT}; }}
.stats .l {{ font-size: .72rem; color: {MUTED}; }}
.list-title {{ font-size: .85rem; font-weight: 500; color: {TEXT}; margin: .75rem 0 .5rem 0; }}
.row {{ display: flex; justify-content: space-between; align-items: center; background: #f8faf9; border-radius: 8px;
  padding: .55rem .75rem; margin-bottom: .4rem; font-size: .82rem; color: {TEXT}; }}
.row .dot {{ display: inline-block; width: 8px; height: 8px; border-radius: 9999px; margin-right: .6rem; }}
.chip {{ display: inline-block; background: #dcfce7; color: #166534; border-radius: 9999px; padding: .2rem .7rem;
  margin: 0 .35rem .35rem 0; font-size: .78rem; }}
</style>
"""

GRAD_CAP = ('<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
            'stroke-linecap="round" stroke-linejoin="round"><path d="M22 10 12 5 2 10l10 5 10-5z"/>'
            '<path d="M6 12v5c3 3 9 3 12 0v-5"/><path d="M22 10v6"/></svg>')

PAGES = {
    "overview": (":material/space_dashboard:", "Overview"),
    "advising": (":material/checklist:", "Support list"),
    "profile": (":material/person_search:", "Student profile"),
    "performance": (":material/monitoring:", "Model performance"),
}


# ---------------------------------------------------------------- helpers
def html(s):
    st.markdown(s, unsafe_allow_html=True)


def pct(x):
    return f"{x:.1%}"


def kpi(label, value, unit="", caption="", badge="", trend="", up=True, good=True, alert=False):
    """up: arrow direction; good: green if the change is good, red if bad."""
    trend_html = f'<span class="trend {"up" if good else "down"}">{"↗" if up else "↘"} {trend}</span>' if trend else ""
    badge_html = f'<span class="badge{" alert" if alert else ""}">{badge}</span>' if badge else ""
    return (f'<div class="kpi"><div class="kpi-top"><span class="kpi-label">{label}</span>{badge_html}</div>'
            f'<div class="kpi-value">{value}<span class="kpi-unit">{unit}</span></div>'
            f'<div class="kpi-bottom"><span class="cap">{caption}</span>{trend_html}</div></div>')


def kpi_row(tiles):
    for col, tile in zip(st.columns(len(tiles)), tiles):
        with col:
            html(tile)


def card_header(title, sub):
    html(f'<p class="card-title">{title}</p><p class="card-sub">{sub}</p>')


def stats(items):
    html('<div class="stats">' + "".join(f'<div><div class="v">{v}</div><div class="l">{l}</div></div>'
                                         for v, l in items) + "</div>")


def status_list(title, rows):
    """rows: (label, value, colour)."""
    html(f'<p class="list-title">{title}</p>' + "".join(
        f'<div class="row"><span><span class="dot" style="background:{c}"></span>{label}</span><span>{value}</span></div>'
        for label, value, c in rows))


def style(chart, height=320):
    return (chart.properties(height=height)
            .configure(font=FONT, background="#ffffff")
            .configure_view(stroke=None)
            .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor="#f1f5f4", domain=False, tickColor=BORDER,
                            labelFontSize=11, titleFontSize=11)
            .configure_legend(orient="bottom", labelColor=TEXT, title=None, symbolType="circle", labelFontSize=12))


def donut(df, cat, val, total_label, order):
    base = alt.Chart(df).encode(
        theta=alt.Theta(f"{val}:Q", stack=True),
        color=alt.Color(f"{cat}:N", sort=order, scale=alt.Scale(domain=order, range=GREENS[:len(order)]),
                        legend=alt.Legend(columns=3, labelLimit=220)),
        order=alt.Order("sort_key:Q"),
        tooltip=[alt.Tooltip(f"{cat}:N", title=""), alt.Tooltip(f"{val}:Q", title="students", format=",")])
    arcs = base.mark_arc(innerRadius=62, outerRadius=118, stroke="#fff", strokeWidth=3)
    total = alt.Chart(pd.DataFrame({"t": [f"{int(df[val].sum()):,}"], "s": [total_label]}))
    center = (total.mark_text(fontSize=24, fontWeight="bold", color=TEXT, dy=-6).encode(text="t:N")
              + total.mark_text(fontSize=11, color=MUTED, dy=14).encode(text="s:N"))
    return style(arcs + center, height=340)


def counts_for_donut(series, order):
    c = series.value_counts().reindex(order).fillna(0).astype(int).rename_axis("cat").reset_index(name="n")
    return c.assign(sort_key=range(len(c)))


@st.cache_data
def load():
    students = pd.read_csv(SCORED)
    allst = pd.read_csv(RES / "overview_students.csv")  # committed; no raw data needed
    curves = pd.read_csv(RES / "at_k_curves_test.csv")
    return students, allst, curves


def read_result(name, **kw):
    """A saved results/ table, or None if the notebook has not written it."""
    path = RES / name
    return pd.read_csv(path, **kw) if path.exists() else None


# ---------------------------------------------------------------- layout
html(CSS)
if not (SCORED.exists() and PARAMS.exists()):
    st.warning("Results not found. Run notebooks/student_support_dss.ipynb from top to bottom first.")
    st.stop()

students, allst, curves = load()
params = json.loads(PARAMS.read_text())
final = json.loads((RES / "final_test_metrics.json").read_text())
st.session_state.setdefault("page", st.query_params.get("page", "overview"))  # ?page=advising also works


def go(page):
    st.session_state.page = page


rail, main = st.columns([1, 15], gap="medium")
with rail:
    with st.container(key="rail"):
        html(f'<div class="rail-logo">{GRAD_CAP}</div>')
        for key, (icon, label) in PAGES.items():
            st.button("", icon=icon, key=f"nav_{key}", help=label, on_click=go, args=(key,),
                      type="primary" if st.session_state.page == key else "secondary")
        html('<div class="rail-avatar">AO</div>')

with main:
    left, right = st.columns([3, 1])
    with left:
        html('<div class="hello"><h1>Hello, Advising Office! 👋</h1>'
             '<p>Who should get one-to-one academic support in semester 2?</p></div>')
    with right:
        html(f'<span class="status-pill"><span class="dot"></span>Model: {final["model"]} · '
             f'test ROC-AUC {final["roc_auc"]:.3f}</span>')
    page = st.session_state.page

    # ------------------------------------------------------------ 1. Overview
    if page == "overview":
        tuition_bad = allst[allst["Tuition fees up to date"] == 0]
        schol = allst[allst["Scholarship holder"] == 1]
        overall = allst[TARGET].mean()
        kpi_row([
            kpi("Students", f"{len(allst):,}", "", "enrolled in ≥ 1 semester-2 unit", "dataset"),
            kpi("Poor in semester 2", f"{overall * 100:.1f}", "%",
                f"{int(allst[TARGET].sum()):,} passed < 50% of their units", "target", alert=True),
            kpi("Tuition overdue", f"{len(tuition_bad):,}", "students", f"{pct(tuition_bad[TARGET].mean())} poor in sem. 2",
                "critical", f"+{(tuition_bad[TARGET].mean() - overall) * 100:.0f} pts vs avg", up=True, good=False,
                alert=True),
            kpi("Scholarship holders", f"{len(schol):,}", "students", f"{pct(schol[TARGET].mean())} poor in sem. 2",
                "protective", f"{(schol[TARGET].mean() - overall) * 100:.0f} pts vs avg", up=False, good=True),
        ])
        st.write("")
        c1, c2 = st.columns(2)
        with c1, st.container(key="card_segments"):
            card_header("Students by academic × financial group",
                        "Semester-1 results (share of units passed) combined with tuition / debt status")
            seg = allst.assign(group=academic_group(allst) + " · " +
                               allst["financial_issue"].map({0: "finances fine", 1: "financial issue"}))
            order = [f"{a} · {f}" for a in ["Good", "Medium", "Weak"] for f in ["finances fine", "financial issue"]]
            st.altair_chart(donut(counts_for_donut(seg["group"], order), "cat", "n", "students", order),
                            theme=None, width="stretch")
            rates = seg.groupby("group")[TARGET].mean()
            status_list("Poor semester-2 rate by group",
                        [(g, pct(rates[g]), RED if rates[g] > 0.5 else GREEN) for g in order])
        with c2, st.container(key="card_courses"):
            card_header("Poor semester-2 rate by course", "Courses with at least 50 students; dashed line = overall rate")
            by_course = (allst.groupby("Course")[TARGET].agg(students="size", rate="mean").reset_index()
                         .query("students >= 50"))
            by_course["Course"] = by_course["Course"].astype(str)
            hi, lo = by_course.loc[by_course["rate"].idxmax()], by_course.loc[by_course["rate"].idxmin()]
            stats([(pct(overall), "Overall"), (pct(hi["rate"]), f"Highest (course {hi['Course']})"),
                   (pct(lo["rate"]), f"Lowest (course {lo['Course']})")])
            bars = alt.Chart(by_course).mark_bar(color=GREEN, cornerRadiusEnd=4, height=14).encode(
                x=alt.X("rate:Q", title="poor semester-2 rate", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
                y=alt.Y("Course:N", sort="-x", title=None),
                tooltip=["Course", alt.Tooltip("students:Q", format=","), alt.Tooltip("rate:Q", format=".1%")])
            rule = alt.Chart(pd.DataFrame({"r": [overall]})).mark_rule(color=RED, strokeDash=[4, 4]).encode(x="r:Q")
            st.altair_chart(style(bars + rule, height=470), theme=None, width="stretch")

    # ------------------------------------------------------------ 2. Support list
    elif page == "advising":
        with st.form("filters", border=False):
            f = st.columns([1.2, 1.2, 0.9, 1.4, 0.9, 0.9, 0.8], vertical_alignment="bottom")
            k = f[0].slider("Support sessions (K)", 10, 300, int(params["default_k"]), step=10)
            share = f[1].slider("Recovery share of K (%)", 0, 100, int(round(params["recovery_share"] * 100)), step=10,
                                help="Recovery: passed < 50% of semester-1 units. Prevention: the rest. "
                                     "Pick 'Single ranking' to ignore the pools.")
            rank_by = f[2].selectbox("Rank by", ["priority", "p", "single"],
                                     format_func={"priority": "P × units", "p": "P only",
                                                  "single": "Single ranking (P × units)"}.get)
            courses = f[3].multiselect("Course", sorted(students["Course"].astype(str).unique()), placeholder="All courses")
            threshold = f[4].number_input("Risk threshold", 0.0, 1.0, float(params["threshold"]), step=0.01, format="%.2f")
            value_cut = f[5].number_input("High-workload cut (units)", 0, 30, int(params["value_cut"]))
            f[6].form_submit_button("Apply Filter", icon=":material/filter_alt:", width="stretch")

        pool = students[students["Course"].astype(str).isin(courses)] if courses else students
        ranked = assign_actions(pool, k=k, threshold=threshold, value_cut=value_cut,
                                recovery_share=None if rank_by == "single" else share / 100,
                                rank_by="p" if rank_by == "p" else "priority")
        top = ranked[ranked["action"] == INVITED]
        prev = top[top["pool"] == "Prevention"]
        prec = top[TARGET].mean() if len(top) else 0.0
        kpi_row([
            kpi("Invited", f"{len(top):,}", f"of {len(ranked):,}", f"{len(top) / max(len(ranked), 1):.0%} of students",
                "K"),
            kpi("Poor performers reached", f"{int(top[TARGET].sum())}", "students", "back-test on the test set",
                "precision", f"{pct(prec)} precision"),
            kpi("Failed units covered", f"{int(top['failed_units_2'].sum()):,}", "units",
                "semester-2 units failed by the invited", "workload"),
            kpi("Prevention pool", f"{len(prev)}", "invited", f"{int(prev[TARGET].sum())} of them poor in sem. 2",
                "early help"),
        ])
        st.write("")
        c1, c2 = st.columns(2)
        with c1, st.container(key="card_actions"):
            card_header("Actions for all students", "K students get 1-1 support; the matrix assigns everyone else")
            order = [INVITED, "Waitlist for 1-1", "Group support", "Reminder / workshop", "No action"]
            st.altair_chart(donut(counts_for_donut(ranked["action"], order), "cat", "n", "students", order),
                            theme=None, width="stretch")
            sup = top.groupby(["pool", "support_type"]).size()
            status_list("Suggested support among the invited",
                        [(f"{p} · {s}", f"{int(n)} students", GREEN) for (p, s), n in sup.items()])
        with c2, st.container(key="card_matrix"):
            card_header("Workload × risk matrix", "Students by risk (threshold) and workload (semester-1 units enrolled)")
            risk = np.where(ranked[P] >= threshold, "High risk", "Low risk")
            value = np.where(ranked[UNITS] >= value_cut, f"High units (≥{value_cut})", f"Low units (<{value_cut})")
            m = (ranked.assign(risk=risk, value=value).groupby(["value", "risk"])
                 .agg(n=(TARGET, "size"), mean_p=(P, "mean"),
                      invited=("action", lambda a: int((a == INVITED).sum()))).reset_index())
            m["label"] = m["n"].map("{:,} students".format) + "\n" + m["invited"].map("{} invited".format)
            stats([(f"{int((risk == 'High risk').sum()):,}", "Above threshold"),
                   (f"{len(top):,}", "Invited (K)"), (f"{int((ranked['action'] == 'Waitlist for 1-1').sum())}", "Waitlist")])
            heat = alt.Chart(m).encode(
                x=alt.X("risk:N", title=None, sort=["Low risk", "High risk"],
                        axis=alt.Axis(orient="top", labelAngle=0, labelFontSize=12)),
                y=alt.Y("value:N", title=None, sort=[f"High units (≥{value_cut})", f"Low units (<{value_cut})"],
                        axis=alt.Axis(labelFontSize=12)))
            rects = heat.mark_rect(cornerRadius=10, stroke="#fff", strokeWidth=6).encode(
                color=alt.Color("mean_p:Q", scale=alt.Scale(domain=[0, 1], range=["#dcfce7", GREEN_DARK]), legend=None),
                tooltip=["value", "risk", alt.Tooltip("n:Q", title="students"), "invited",
                         alt.Tooltip("mean_p:Q", title="mean P(poor sem. 2)", format=".0%")])
            text = heat.mark_text(fontSize=13, fontWeight="bold", lineBreak="\n").encode(
                text="label:N", color=alt.condition(alt.datum.mean_p > 0.5, alt.value("#fff"), alt.value(TEXT)))
            st.altair_chart(style(rects + text, height=380), theme=None, width="stretch")

        show = ["rank", "student_id", "pool", "Course", UNITS, "pass_rate_1", "financial_issue", P,
                "priority", "support_type", "main_reasons"]
        cfg = {P: st.column_config.ProgressColumn("P(poor sem. 2)", min_value=0, max_value=1, format="percent"),
               "pass_rate_1": st.column_config.NumberColumn("sem-1 share passed", format="percent"),
               UNITS: st.column_config.NumberColumn("units enrolled"),
               "priority": st.column_config.NumberColumn("priority", format="%.2f")}
        with st.container(key="card_topk"):
            card_header(f"{len(top)} students invited to 1-1 support",
                        "Sorted by overall rank; main reasons come from the Logistic Regression itself")
            st.dataframe(top[show], hide_index=True, column_config=cfg, height=420)
        nxt = ranked[(ranked["pool"] == "Prevention") & (ranked["action"] != INVITED)].head(20)
        with st.container(key="card_next"):
            card_header("Prevention pool: next in line (not invited)",
                        "Passed ≥ 50% of semester-1 units; highest priority among those left out")
            st.dataframe(nxt[show], hide_index=True, column_config=cfg, height=300)

    # ------------------------------------------------------------ 3. Student profile
    elif page == "profile":
        order = students.sort_values("rank").set_index("student_id")
        with st.container(key="card_pick"):
            sid = st.selectbox("Select student (ordered by priority rank)", order.index,
                               format_func=lambda s: f"Student #{s}  ·  rank {int(order.loc[s, 'rank'])}  ·  "
                                                     f"{order.loc[s, 'pool']}  ·  P {order.loc[s, P]:.0%}")
        s = order.loc[sid]
        high = s[P] >= params["threshold"]
        kpi_row([
            kpi("P(poor semester 2)", f"{s[P] * 100:.1f}", "%", final["model"], "high" if high else "low", alert=high),
            kpi("Priority rank", f"{int(s['rank'])}", f"of {len(students)}", f"{s['pool']} pool, rank {int(s['pool_rank'])}",
                "rank"),
            kpi("Action", s["action"], "", f"at K = {params['default_k']}, "
                f"{params['recovery_share']:.0%} recovery", "decision"),
            kpi("Suggested support", s["support_type"], "", "from academic × financial group", "support"),
        ])
        st.write("")
        c1, c2 = st.columns(2)
        with c1, st.container(key="card_sem1"):
            card_header("Semester-1 results", "Curricular units in the first semester")
            rows = [(c.replace("Curricular units 1st sem ", "").strip("()").capitalize(), f"{s[c]:g}", GREEN)
                    for c in SEM1_COLS]
            rows += [("Share of units passed", pct(s["pass_rate_1"]), RED if s["pass_rate_1"] < POOL_CUT else GREEN),
                     ("Failed units", f"{int(s['failed_units_1'])}", RED if s["failed_units_1"] > 0 else GREEN)]
            status_list("Results", rows)
        with c2, st.container(key="card_fin"):
            card_header("Finances and profile", "Known at the end of semester 1")
            yn = {0: "No", 1: "Yes"}
            status_list("Finances", [
                ("Tuition fees up to date", yn[s["Tuition fees up to date"]], GREEN if s["Tuition fees up to date"] else RED),
                ("Debtor", yn[s["Debtor"]], RED if s["Debtor"] else GREEN),
                ("Scholarship holder", yn[s["Scholarship holder"]], GREEN),
                ("Course", str(s["Course"]), GREEN), ("Age group", s["age_group"], GREEN),
                ("Attendance", "Daytime" if s["Daytime/evening attendance"] == 1 else "Evening", GREEN)])
            html('<p class="list-title">Main reasons (from the model)</p>' +
                 "".join(f'<span class="chip">{r.strip()}</span>' for r in str(s["main_reasons"]).split(",") if r.strip()))
            st.caption(f"Actual result (known only because this is the test set): passed {s['pass_rate_2']:.0%} of "
                       f"semester-2 units ({'poor' if s[TARGET] else 'not poor'}); final outcome: {s['Target']}")
        st.caption("The probability is a statistical estimate from historical data, not a judgement of the student's ability.")

    # ------------------------------------------------------------ 4. Model performance
    else:
        kpi_row([
            kpi("ROC-AUC", f"{final['roc_auc']:.3f}", "", "test set, run once", "test"),
            kpi("PR-AUC", f"{final['pr_auc']:.3f}", "", f"base rate {pct(final['base_rate'])}", "test"),
            kpi("Recall", f"{final['recall'] * 100:.1f}", "%", f"{final['tp']} of {final['tp'] + final['fn']} poor performers",
                "target 80%", alert=final["recall"] < 0.8),
            kpi("Precision", f"{final['precision'] * 100:.1f}", "%", f"threshold {final['threshold']:.2f}", "normal"),
        ])
        st.write("")
        c1, c2 = st.columns(2)
        with c1, st.container(key="card_atk"):
            card_header("Precision@K: model vs baselines", "Share of invited students who were poor in semester 2 (test set)")
            names = list(dict.fromkeys(curves["ranking"]))
            p100 = curves[curves["K"] == 100].set_index("ranking")["precision"]
            stats([(pct(p100[n]), f"{n.split(':')[0].split(' ')[0]} @ K=100") for n in names[:3]])
            lines = alt.Chart(curves).mark_line(strokeWidth=2.5, point=alt.OverlayMarkDef(size=28)).encode(
                x=alt.X("K:Q", title=f"K (students invited, out of {len(students)})"),
                y=alt.Y("precision:Q", title=None, axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("ranking:N", sort=names,
                                scale=alt.Scale(domain=names, range=[GREEN, "#14532d", "#86efac", "#f59e0b", "#9ca3af"])),
                tooltip=["ranking", "K", alt.Tooltip("precision:Q", format=".1%")])
            base = alt.Chart(pd.DataFrame({"b": [final["base_rate"]]})).mark_rule(
                color=RED, strokeDash=[4, 4], strokeWidth=1.5).encode(y="b:Q")
            st.altair_chart(style(lines + base, height=360), theme=None, width="stretch")
        with c2, st.container(key="card_calib"):
            calib = read_result("calibration_val.csv")
            card_header("Calibration", "Predicted P vs observed share poor, validation set (10 equal-size bins)")
            stats([(f"{final['brier']:.3f}", "Brier score (test)"), (pct(final["specificity"]), "Specificity (test)"),
                   (f"{final['flagged']}", "Flagged at threshold")])
            if calib is not None:
                diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(
                    color=MUTED, strokeDash=[4, 4]).encode(x="x:Q", y="y:Q")
                pts = alt.Chart(calib).encode(
                    x=alt.X("mean_predicted:Q", title="mean predicted P", axis=alt.Axis(format="%")),
                    y=alt.Y("observed_rate:Q", title="observed share poor", axis=alt.Axis(format="%")))
                chart = diag + pts.mark_line(color=GREEN, strokeWidth=2.5) + pts.mark_circle(color=GREEN, size=90).encode(
                    tooltip=[alt.Tooltip("mean_predicted:Q", format=".1%"), alt.Tooltip("observed_rate:Q", format=".1%")])
                st.altair_chart(style(chart, height=320), theme=None, width="stretch")

        c3, c4 = st.columns(2)
        with c3, st.container(key="card_hard"):
            card_header("The harder group", "Test students who passed ≥ 50% of semester-1 units: where the model beats the rules")
            sub = read_result("subgroup_test.csv", index_col=0)
            if sub is not None:
                st.dataframe(sub.style.format("{:.3f}"), width="stretch")
            status_list("Model vs baselines (5-fold CV on train, ROC-AUC)", [
                (n, f"{r['roc_auc_mean']:.3f} ± {r['roc_auc_std']:.3f}", GREEN if "(main)" in n else MUTED)
                for n, r in pd.read_csv(RES / "model_comparison.csv", index_col=0).iterrows()])
        with c4, st.container(key="card_coef"):
            card_header("What drives the risk", "Odds ratio per one-sd increase (scaled inputs); above 1 raises the risk")
            coef = read_result("coefficients.csv", index_col=0)
            if coef is not None:
                coef = coef.reset_index(names="variable")
                coef["effect"] = np.where(coef["odds_ratio"] > 1, "raises risk", "lowers risk")
                bars = alt.Chart(coef).mark_bar(cornerRadiusEnd=4, height=18).encode(
                    x=alt.X("odds_ratio:Q", title="odds ratio", scale=alt.Scale(type="log", domain=[0.1, 2])),
                    x2=alt.datum(1),
                    y=alt.Y("variable:N", sort=alt.EncodingSortField("coefficient", order="ascending"), title=None),
                    color=alt.Color("effect:N", scale=alt.Scale(domain=["lowers risk", "raises risk"], range=[GREEN, RED])),
                    tooltip=["variable", alt.Tooltip("coefficient:Q", format=".2f"), alt.Tooltip("odds_ratio:Q", format=".2f")])
                one = alt.Chart(pd.DataFrame({"x": [1]})).mark_rule(color=MUTED).encode(x="x:Q")
                st.altair_chart(style(bars + one, height=320), theme=None, width="stretch")
                st.caption("Associations from historical data, not causal effects.")
        st.caption("The probability is a statistical estimate from historical data at one institution, "
                   "not a judgement of a student's ability.")
