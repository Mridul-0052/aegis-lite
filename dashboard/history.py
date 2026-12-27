"""Checks made during this visit."""

from collections import Counter
from html import escape

import streamlit as st

from aegis.history import HistoryError
from aegis.schemas import Label
from dashboard import parts
from dashboard.state import load_history


def fetch() -> list[dict]:
    history = load_history()
    if history is None:
        return st.session_state.checks
    try:
        return history.recent(st.session_state.visitor)
    except HistoryError as error:
        st.error(str(error))
        st.stop()


def outcome(row: dict) -> str:
    if row["original_answer"] != row["final_answer"]:
        return "Corrected"
    if not row["claims"]:
        return "No claims found"
    supported = all(claim["label"] == Label.SUPPORTED.value for claim in row["claims"])
    return "Confirmed" if supported else "Not confirmed"


parts.heading("Verification History", "The latest checks from this visit. Other visitors' checks are never shown.")
rows = fetch()
if not rows:
    st.info("Nothing here yet. Verify an answer and it will be listed on this page.", icon=":material/history:")
    st.page_link("dashboard/verify.py", label="Verify an answer", icon=":material/arrow_forward:")
    st.stop()

counts = Counter(Label(claim["label"]) for row in rows for claim in row["claims"])
parts.stats(
    parts.stat("Answers checked", str(len(rows))),
    parts.stat("Answers corrected", str(sum(outcome(row) == "Corrected" for row in rows))),
    parts.stat("Claims checked", str(sum(counts.values()))),
    parts.stat("Average time", f"{sum(row['seconds'] for row in rows) / len(rows):.1f} s"),
)
parts.distribution(counts, "Claim status across these checks")

for number, row in enumerate(rows):
    with st.expander(f"{row['question']} · {outcome(row)}", expanded=number == 0):
        parts.answers(row["original_answer"], row["final_answer"], outcome(row) == "Confirmed")
        for claim in row["claims"]:
            st.html(f'<div class="ae-claim">{parts.badge(Label(claim["label"]))}<p>{escape(claim["text"])}</p></div>')
        when = row["created_at"][:16].replace("T", " ")
        st.caption(f"{when} UTC. {row['seconds']:.1f} s. Model: {row['model'].split('/')[-1]}.")
