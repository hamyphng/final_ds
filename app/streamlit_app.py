"""Step 8 (§11.2): Slate Planner DSS. Run: streamlit run app/streamlit_app.py

Loads frozen artifacts (artifacts/origins, artifacts/results) and the per-film app data (app/data, built by
app/build_data.py); never retrains a model. Pages live in app/pages/ and Streamlit lists them in file-name order.
"""
import pandas as pd
import streamlit as st

import common as cm

cm.page_setup("Home")
cm.sidebar_common(show_block=False)

st.title("From Forecast to Slate")
st.markdown("**Decision support for a studio slate committee**: which kinds of films have paid off, how strong each "
            "candidate looks about 4 weeks before release, and which slate fits the budget and the committee's risk "
            "appetite. The DSS recommends; the committee decides.")

c1, c2, c3, c4 = st.columns(4)
pages = [
    (c1, "1 · Market scorecard", "Intelligence", "Family × budget-tier returns and downside, project archetypes, trends."),
    (c2, "2 · Forecast explorer", "Design", "Forecast, 80% interval, P(M ≥ 1/s) and SHAP drivers for a candidate or a hand-entered project."),
    (c3, "3 · Slate planner", "Design → Choice", "Live knapsack: budget, risk stance, caps, policy, lock/exclude, scenarios, what-if."),
    (c4, "4 · Evidence", "Review", "Held-out accuracy, interval coverage and retrospective slate ranking against baselines."),
]
for col, name, phase, text in pages:
    with col:
        st.markdown(f"#### {name}")
        st.caption(phase)
        st.write(text)

st.subheader("Decisions this dashboard supports")
st.dataframe(pd.DataFrame([
    ("D1", "Which segments to prioritise", "Intelligence", "Scorecard heatmap, risk–return map, archetypes"),
    ("D2", "Which segments to avoid or cap", "Intelligence", "P10 multiple, hit rate, thin-cell flags"),
    ("D3", "Back, condition or drop one project", "Design", "Forecast, interval, P(M ≥ 1/s), SHAP, similar films"),
    ("D4", "Risk stance (w)", "Design → Choice", "Three-stance comparison, frontier; evidence replay"),
    ("D5", "Total budget and investment policy", "Design", "Return on capital, unspent budget, budget sensitivity"),
    ("D6", "Diversification caps (ρ, ρc, Hmax)", "Design", "Mix vs caps, cost of constraints"),
    ("D7", "Final slate", "Choice", "Slate table, pick robustness, decision log"),
    ("D8", "Override the model (lock / exclude)", "Choice", "Forecast profit given up by the override"),
    ("D9", "Go / no-go this period", "Choice", "Hurdles p_min and h, closest-to-passing list"),
    ("D10", "Distribution terms (studio share s)", "Design", "Sensitivity of the slate to s, break-even 1/s"),
    ("D11", "How much to trust the forecasts", "Review", "Δ vs baselines per block, coverage, reliability"),
], columns=["#", "Decision", "Phase", "Where to look"]), hide_index=True, width="stretch")

st.subheader("Data status")
d = cm.app_data()
if d is None:
    st.info("Frozen artifacts are loaded, so the market scorecard and the forecast-accuracy evidence work now. "
            "The forecast explorer and the slate planner need per-film data built from the Kaggle files "
            "(not redistributed in the repository). Build it locally with `python run_pipeline.py` and "
            "`python app/build_data.py`, then upload `app/app_data.zip` here (kept for this browser session only).")
    up = st.file_uploader("Upload app_data.zip", type="zip")
    if up is not None:
        try:
            st.session_state["uploaded_app_data"] = cm.read_zip(up.getvalue())
            st.success("Per-film data loaded for this session.")
            st.rerun()
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not read the zip: {e}")
else:
    meta = d.get("meta", {})
    cand = d["candidates"]
    st.success(f"Per-film data loaded (built {meta.get('built', '?')}): {len(cand):,} planner candidates from test.csv "
               f"with a credible budget, 2010–2017.")
    counts = cand.groupby("block").size().rename("candidates").to_frame().T
    st.dataframe(counts, width="stretch")
    st.caption(f"Excluded: {meta.get('excluded_before_2010', '?')} test films released before 2010 (no valid origin "
               f"model) and {meta.get('excluded_no_credible_budget', '?')} without a credible budget.")

with st.expander("How to read this tool (caveats)"):
    st.markdown(
        "- **Candidates are hypothetical pitches.** They are real `test.csv` films that were already released; the planner "
        "never shows their outcomes. Each is scored only by the origin model whose data ends before its release block.\n"
        "- **Profit is a proxy**: π = s·R − B, all money in 2017 US dollars (CPI-U). Marketing and distribution terms are not observed.\n"
        "- **The evidence page is retrospective slate ranking** on released films, not proof that real green-light decisions would improve.\n"
        "- TMDB is a single snapshot (about 2018–19), so 'known 4 weeks before release' is an assumption that cannot be verified.")
