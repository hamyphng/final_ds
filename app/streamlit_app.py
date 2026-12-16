"""DSS dashboard (Step 8). Reads saved results only; never retrains.

Run:  streamlit run app/streamlit_app.py
Needs notebooks/dropout_dss.ipynb to have run (it writes results/, figures/ and data/processed/clean.csv).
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
UNITS, TARGET = "Curricular units 1st sem (enrolled)", "dropout"
SEM1_COLS = [f"Curricular units 1st sem ({c})"
             for c in ("credited", "enrolled", "evaluations", "approved", "grade", "without evaluations")]


# The two rules the dashboard re-applies live (K slider, filters). Same logic as Sections 3 and 6
# of notebooks/dropout_dss.ipynb; an app cannot import a notebook, so they are repeated here.
def academic_group(df):
    """Good (pass_rate_1 >= 0.8), Medium (0.4-0.8), Weak (< 0.4 or no exam taken)."""
    weak = (df["pass_rate_1"] < 0.4) | (df["no_eval_1"] == 1)
    return pd.Series(np.select([weak, df["pass_rate_1"] >= 0.8], ["Weak", "Good"], "Medium"), index=df.index)


def assign_actions(students, k, threshold, value_cut, rank_by="priority"):
    """Rank by P x max(units, 1) or by P, invite the top-K, give everyone else a matrix action."""
    out = students.copy()
    out["priority"] = out["p_dropout"] * out[UNITS].astype(float).clip(lower=1)
    sort_col = "priority" if rank_by == "priority" else "p_dropout"
    out = out.sort_values(sort_col, ascending=False, kind="mergesort").reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1)
    high_risk, high_value = out["p_dropout"] >= threshold, out[UNITS] >= value_cut
    out["action"] = np.select([out["rank"] <= k, high_risk & high_value, high_risk, high_value],
                              ["1-1 advising", "Waitlist for 1-1", "Group support", "Reminder / workshop"],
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
    "advising": (":material/checklist:", "Advising list"),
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
    allst = pd.read_csv(ROOT / "data" / "processed" / "clean.csv")
    curves = pd.read_csv(RES / "at_k_curves_test.csv")
    return students, allst, curves


# ---------------------------------------------------------------- layout
html(CSS)
if not (SCORED.exists() and PARAMS.exists()):
    st.warning("Results not found. Run notebooks/dropout_dss.ipynb from top to bottom first.")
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
        html('<div class="hello"><h1>Hello, Advising Office! 👋</h1><p>What are you looking for today?</p></div>')
    with right:
        html(f'<span class="status-pill"><span class="dot"></span>Model: {final["model"].replace("_", " ").title()} · '
             f'test ROC-AUC {final["roc_auc"]:.3f}</span>')
    page = st.session_state.page

    # ------------------------------------------------------------ 1. Overview
    if page == "overview":
        tuition_bad = allst[allst["Tuition fees up to date"] == 0]
        schol = allst[allst["Scholarship holder"] == 1]
        overall = allst[TARGET].mean()
        kpi_row([
            kpi("Students", f"{len(allst):,}", "", "Graduate + Dropout", "dataset"),
            kpi("Dropout rate", f"{overall * 100:.1f}", "%", f"{int(allst[TARGET].sum()):,} dropped out", "high", alert=True),
            kpi("Tuition overdue", f"{len(tuition_bad):,}", "students", f"{pct(tuition_bad[TARGET].mean())} drop out",
                "critical", f"+{(tuition_bad[TARGET].mean() - overall) * 100:.0f} pts vs avg", up=True, good=False,
                alert=True),
            kpi("Scholarship holders", f"{len(schol):,}", "students", f"{pct(schol[TARGET].mean())} drop out",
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
            status_list("Dropout rate by group", [(g, pct(rates[g]), RED if rates[g] > 0.5 else GREEN) for g in order])
        with c2, st.container(key="card_courses"):
            card_header("Dropout rate by course", "Courses with at least 50 students; dashed line = overall rate")
            by_course = (allst.groupby("Course")[TARGET].agg(students="size", rate="mean").reset_index()
                         .query("students >= 50"))
            by_course["Course"] = by_course["Course"].astype(str)
            hi, lo = by_course.loc[by_course["rate"].idxmax()], by_course.loc[by_course["rate"].idxmin()]
            stats([(pct(overall), "Overall"), (pct(hi["rate"]), f"Highest (course {hi['Course']})"),
                   (pct(lo["rate"]), f"Lowest (course {lo['Course']})")])
            bars = alt.Chart(by_course).mark_bar(color=GREEN, cornerRadiusEnd=4, height=14).encode(
                x=alt.X("rate:Q", title="dropout rate", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
                y=alt.Y("Course:N", sort="-x", title=None),
                tooltip=["Course", alt.Tooltip("students:Q", format=","), alt.Tooltip("rate:Q", format=".1%")])
            rule = alt.Chart(pd.DataFrame({"r": [overall]})).mark_rule(color=RED, strokeDash=[4, 4]).encode(x="r:Q")
            st.altair_chart(style(bars + rule, height=470), theme=None, width="stretch")

    # ------------------------------------------------------------ 2. Advising list
    elif page == "advising":
        with st.form("filters", border=False):
            f = st.columns([1.3, 1, 1.6, 1, 1, 0.8], vertical_alignment="bottom")
            k = f[0].slider("Advising sessions (K)", 10, 300, int(params["default_k"]), step=10)
            rank_by = f[1].selectbox("Rank by", ["priority", "p"],
                                     format_func={"priority": "P × units", "p": "P only"}.get)
            courses = f[2].multiselect("Course", sorted(students["Course"].astype(str).unique()), placeholder="All courses")
            threshold = f[3].number_input("Risk threshold", 0.0, 1.0, float(params["threshold"]), step=0.01, format="%.2f")
            value_cut = f[4].number_input("High-value cut (units)", 0, 30, int(params["value_cut"]))
            f[5].form_submit_button("Apply Filter", icon=":material/filter_alt:", width="stretch")

        pool = students[students["Course"].astype(str).isin(courses)] if courses else students
        ranked = assign_actions(pool, k=k, threshold=threshold, value_cut=value_cut, rank_by=rank_by)
        top = ranked[ranked["action"] == "1-1 advising"]
        prec = top[TARGET].mean() if len(top) else 0.0
        kpi_row([
            kpi("Invited", f"{len(top):,}", f"of {len(ranked):,}", "1-1 advising sessions", "K"),
            kpi("Dropouts reached", f"{int(top[TARGET].sum())}", "students", "back-test on the test set", "precision",
                f"{pct(prec)} precision"),
            kpi("Units reached", f"{int(top.loc[top[TARGET] == 1, UNITS].sum()):,}", "units",
                "semester-1 units of dropouts reached", "value"),
            kpi("Lift", f"{prec / pool[TARGET].mean():.2f}", "×", "vs inviting at random", "normal"),
        ])
        st.write("")
        c1, c2 = st.columns(2)
        with c1, st.container(key="card_actions"):
            card_header("Actions for all students", "Top-K get 1-1 advising; the matrix assigns everyone else")
            order = ["1-1 advising", "Waitlist for 1-1", "Group support", "Reminder / workshop", "No action"]
            st.altair_chart(donut(counts_for_donut(ranked["action"], order), "cat", "n", "students", order),
                            theme=None, width="stretch")
            sup = top["support_type"].value_counts()
            status_list("Suggested support among the invited",
                        [(s, f"{int(n)} students", GREEN) for s, n in sup.items()])
        with c2, st.container(key="card_matrix"):
            card_header("Value × risk matrix", "Students by risk (threshold) and value (units enrolled)")
            risk = np.where(ranked["p_dropout"] >= threshold, "High P(dropout)", "Low P(dropout)")
            value = np.where(ranked[UNITS] >= value_cut, f"High units (≥{value_cut})", f"Low units (<{value_cut})")
            m = (ranked.assign(risk=risk, value=value).groupby(["value", "risk"])
                 .agg(n=(TARGET, "size"), mean_p=("p_dropout", "mean"),
                      invited=("action", lambda a: int((a == "1-1 advising").sum()))).reset_index())
            m["label"] = m["n"].map("{:,} students".format) + "\n" + m["invited"].map("{} invited".format)
            stats([(f"{int((risk == 'High P(dropout)').sum()):,}", "Above threshold"),
                   (f"{len(top):,}", "Invited (K)"), (f"{int((ranked['action'] == 'Waitlist for 1-1').sum())}", "Waitlist")])
            heat = alt.Chart(m).encode(
                x=alt.X("risk:N", title=None, sort=["Low P(dropout)", "High P(dropout)"],
                        axis=alt.Axis(orient="top", labelAngle=0, labelFontSize=12)),
                y=alt.Y("value:N", title=None, sort=[f"High units (≥{value_cut})", f"Low units (<{value_cut})"],
                        axis=alt.Axis(labelFontSize=12)))
            rects = heat.mark_rect(cornerRadius=10, stroke="#fff", strokeWidth=6).encode(
                color=alt.Color("mean_p:Q", scale=alt.Scale(domain=[0, 1], range=["#dcfce7", GREEN_DARK]), legend=None),
                tooltip=["value", "risk", alt.Tooltip("n:Q", title="students"), "invited",
                         alt.Tooltip("mean_p:Q", title="mean P(dropout)", format=".0%")])
            text = heat.mark_text(fontSize=13, fontWeight="bold", lineBreak="\n").encode(
                text="label:N", color=alt.condition(alt.datum.mean_p > 0.5, alt.value("#fff"), alt.value(TEXT)))
            st.altair_chart(style(rects + text, height=380), theme=None, width="stretch")

        show = ["rank", "student_id", "Course", UNITS, "pass_rate_1", "financial_issue", "p_dropout",
                "priority", "support_type", "main_reasons"]
        cfg = {"p_dropout": st.column_config.ProgressColumn("P(dropout)", min_value=0, max_value=1, format="percent"),
               "pass_rate_1": st.column_config.NumberColumn("share passed", format="percent"),
               UNITS: st.column_config.NumberColumn("units enrolled"),
               "priority": st.column_config.NumberColumn("priority", format="%.2f")}
        with st.container(key="card_topk"):
            card_header(f"Top {len(top)}: invite to 1-1 advising", "Sorted by priority; main reasons from Logistic Regression")
            st.dataframe(top[show], hide_index=True, column_config=cfg, height=420)
        zero = ranked[(ranked[UNITS] == 0) & (ranked["rank"] > k)].sort_values("p_dropout", ascending=False)
        with st.container(key="card_zero"):
            card_header(f"Enrolled in 0 units in semester 1, not in the top-K ({len(zero)})",
                        "Sorted by P(dropout). Review separately: their priority score uses a value of 1 unit")
            st.dataframe(zero[show], hide_index=True, column_config=cfg, height=300)

    # ------------------------------------------------------------ 3. Student profile
    elif page == "profile":
        order = students.sort_values("rank").set_index("student_id")
        with st.container(key="card_pick"):
            sid = st.selectbox("Select student (ordered by priority rank)", order.index,
                               format_func=lambda s: f"Student #{s}  ·  rank {int(order.loc[s, 'rank'])}  ·  "
                                                     f"P(dropout) {order.loc[s, 'p_dropout']:.0%}")
        s = order.loc[sid]
        high = s["p_dropout"] >= params["threshold"]
        kpi_row([
            kpi("P(dropout)", f"{s['p_dropout'] * 100:.1f}", "%", "Random Forest", "high" if high else "low", alert=high),
            kpi("Priority rank", f"{int(s['rank'])}", f"of {len(students)}", "P × units ranking", "rank"),
            kpi("Action", s["action"], "", f"at K = {params['default_k']}", "decision"),
            kpi("Suggested support", s["support_type"], "", "from academic × financial group", "support"),
        ])
        st.write("")
        c1, c2 = st.columns(2)
        with c1, st.container(key="card_sem1"):
            card_header("Semester-1 results", "Curricular units in the first semester")
            rows = [(c.replace("Curricular units 1st sem ", "").strip("()").capitalize(), f"{s[c]:g}", GREEN)
                    for c in SEM1_COLS]
            rows += [("Share of units passed", pct(s["pass_rate_1"]), RED if s["pass_rate_1"] < 0.4 else GREEN),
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
            html('<p class="list-title">Main reasons (Logistic Regression)</p>' +
                 "".join(f'<span class="chip">{r.strip()}</span>' for r in str(s["main_reasons"]).split(",") if r.strip()))
            st.caption(f"Actual outcome (known only because this is the test set): {s['Target']}")

    # ------------------------------------------------------------ 4. Model performance
    else:
        kpi_row([
            kpi("ROC-AUC", f"{final['roc_auc']:.3f}", "", "test set, run once", "test"),
            kpi("PR-AUC", f"{final['pr_auc']:.3f}", "", f"base rate {pct(students[TARGET].mean())}", "test"),
            kpi("Recall", f"{final['recall'] * 100:.1f}", "%", f"{final['tp']} of {final['tp'] + final['fn']} dropouts",
                "optimal"),
            kpi("Precision", f"{final['precision'] * 100:.1f}", "%", f"threshold {final['threshold']:.2f}", "normal"),
        ])
        st.write("")
        c1, c2 = st.columns(2)
        with c1, st.container(key="card_atk"):
            card_header("Precision@K: model vs baselines", "Share of invited students who truly drop out (test set)")
            names = ["Model: P(dropout)", "B2 most failed units", "B3 debtor first", "B1 random"]
            p100 = curves[curves["K"] == 100].set_index("ranking")["precision"]
            stats([(pct(p100["Model: P(dropout)"]), "Model @ K=100"), (pct(p100["B2 most failed units"]), "B2 @ K=100"),
                   (pct(p100["B1 random"]), "Random @ K=100")])
            lines = alt.Chart(curves).mark_line(strokeWidth=2.5, point=alt.OverlayMarkDef(size=28)).encode(
                x=alt.X("K:Q", title="K (students invited)"),
                y=alt.Y("precision:Q", title=None, axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("ranking:N", sort=names,
                                scale=alt.Scale(domain=names, range=[GREEN, "#14532d", "#86efac", "#9ca3af"])),
                tooltip=["ranking", "K", alt.Tooltip("precision:Q", format=".1%")])
            base = alt.Chart(pd.DataFrame({"b": [students[TARGET].mean()]})).mark_rule(
                color=RED, strokeDash=[4, 4], strokeWidth=1.5).encode(y="b:Q")
            st.altair_chart(style(lines + base, height=360), theme=None, width="stretch")
        with c2, st.container(key="card_timing"):
            card_header("Warning time", "CV ROC-AUC with admission / + semester 1 / + semester 2 information")
            timing = pd.read_csv(RES / "scenario_warning_time.csv", index_col=0).reset_index(names="time")
            stats([(f"{v:.3f}", t.replace(" (main)", "")) for t, v in zip(timing["time"], timing["roc_auc_mean"])])
            pts = alt.Chart(timing).encode(x=alt.X("time:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
                                           y=alt.Y("roc_auc_mean:Q", title="CV ROC-AUC", scale=alt.Scale(domain=[0.5, 1])))
            chart = (pts.mark_line(color=GREEN, strokeWidth=2.5)
                     + pts.mark_circle(color=GREEN, size=110).encode(
                         tooltip=["time", alt.Tooltip("roc_auc_mean:Q", format=".3f"), alt.Tooltip("roc_auc_std:Q", format=".3f")])
                     + pts.mark_errorbar(color=GREEN_DARK).encode(y=alt.Y("lo:Q", title="CV ROC-AUC"), y2="hi:Q").transform_calculate(
                         lo="datum.roc_auc_mean - datum.roc_auc_std", hi="datum.roc_auc_mean + datum.roc_auc_std"))
            st.altair_chart(style(chart, height=360), theme=None, width="stretch")
            status_list("Model comparison (5-fold CV on train, ROC-AUC)", [
                (n.replace("_", " "), f"{r['roc_auc_mean']:.3f} ± {r['roc_auc_std']:.3f}", GREEN if n == final["model"] else MUTED)
                for n, r in pd.read_csv(RES / "model_comparison.csv", index_col=0).iterrows()])
