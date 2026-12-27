"""Verification dashboard. Run with: streamlit run app.py"""

from pathlib import Path

import streamlit as st

from aegis.config import Settings
from dashboard.state import PROVIDERS, load_history, start_session

REPOSITORY = "https://github.com/Mridul-0052/aegis-lite"
HERE = Path(__file__).parent / "dashboard"

st.set_page_config(page_title="AEGIS Lite", page_icon=str(HERE / "icon.svg"), layout="wide")
st.html(HERE / "style.css")
st.logo(str(HERE / "logo.svg"), size="large", icon_image=str(HERE / "icon.svg"))
start_session()

page = st.navigation(
    [
        st.Page("dashboard/verify.py", title="Verify Answer", icon=":material/verified_user:", default=True),
        st.Page("dashboard/history.py", title="Verification History", icon=":material/history:", url_path="history"),
        st.Page("dashboard/evaluation.py", title="Evaluation Dashboard", icon=":material/monitoring:", url_path="evaluation"),
        st.Page("dashboard/settings.py", title="Settings", icon=":material/tune:", url_path="settings"),
    ]
)

settings = Settings.from_env()
with st.sidebar:
    provider = st.selectbox(
        "Model provider",
        list(PROVIDERS),
        format_func=lambda name: PROVIDERS[name] + ("" if name in settings.enabled_providers else " (not enabled)"),
        key="provider",
        persist_state="session",
    )
    if provider in settings.enabled_providers:
        st.caption(settings.model_of(provider).split("/")[-1])
    else:
        st.caption("Not enabled on this server. See Settings for how to turn it on.")
    if load_history():
        st.caption("Checks are saved to a database. Please don't enter anything private.")
    st.link_button("Code on GitHub", REPOSITORY, icon=":material/code:", type="tertiary")

page.run()
