"""Step 8 (§11.2): Slate Planner DSS. Run: streamlit run app/streamlit_app.py

Router only: loads frozen artifacts (artifacts/origins, artifacts/results) and the per-film app data (app/data, built by
app/build_data.py) through the pages; never retrains a model. Page content lives in app/home.py and app/views/.
"""
import streamlit as st

nav = st.navigation({
    "": [st.Page("home.py", title="Home", icon=":material/home:", default=True)],
    "Decide": [
        st.Page("views/1_Market_scorecard.py", title="Market scorecard", icon=":material/grid_view:"),
        st.Page("views/2_Forecast_explorer.py", title="Forecast explorer", icon=":material/query_stats:"),
        st.Page("views/3_Slate_planner.py", title="Slate planner", icon=":material/view_kanban:"),
    ],
    "Review": [st.Page("views/4_Evidence.py", title="Evidence", icon=":material/fact_check:")],
})
nav.run()
