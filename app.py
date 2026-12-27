"""Demo page. Run with: streamlit run app.py"""

import ctypes
import json
import logging
import sys
import uuid

import streamlit as st

from aegis.config import ROOT, Settings
from aegis.history import History, HistoryError, build_history
from aegis.llm import LLMError
from aegis.pipeline import TURN, Aegis
from aegis.schemas import Label

MARKS = {Label.SUPPORTED: "✅ Supported", Label.CONTRADICTED: "❌ Contradicted", Label.INSUFFICIENT: "❔ Not enough evidence"}

MAX_QUESTION, MAX_ANSWER = 300, 400

st.set_page_config(page_title="AEGIS Lite", page_icon="🛡️")
st.title("AEGIS Lite")
st.caption("Checks each factual claim in an AI answer against documents, and corrects only the sentences that fail.")


@st.cache_resource(show_spinner="Loading models and documents")
def load() -> Aegis:
    return Aegis.from_settings(Settings.from_env())


@st.cache_resource
def load_history() -> History | None:
    return build_history()


def free_memory() -> None:
    """Hand unused memory back to the system. Without this, a free server fills up after a few checks."""
    if sys.platform == "linux":
        ctypes.CDLL(None).malloc_trim(0)


def show_check() -> None:
    with st.form("check"):
        question = st.text_input("Question", "When did the Black Death reach England?", max_chars=MAX_QUESTION)
        answer = st.text_area(
            "Answer to check", placeholder="Leave empty to have the model answer first", max_chars=MAX_ANSWER
        )
        submitted = st.form_submit_button("Check answer")
    if not submitted or not question.strip():
        return
    with st.spinner("Waiting for another visitor's check to finish"):
        ready = TURN.acquire(timeout=Settings.from_env().max_wait_seconds)
    if not ready:
        st.warning("Too many people are checking answers right now. Please try again in a minute.")
        return
    try:
        aegis = load()
        with st.spinner("Checking. This can take a minute."):
            if not answer.strip():
                answer, _ = aegis.answer(question)
            result = aegis.verify(question, answer)
    except LLMError as error:
        logging.getLogger(__name__).warning("Check failed: %s", error)
        st.error("The model could not read that answer. Please try again, or shorten it.")
        return
    finally:
        free_memory()
        TURN.release()
    if history := load_history():
        try:
            history.save(result, aegis.llm.name, st.session_state.visitor)
        except HistoryError as error:
            st.warning(f"This check was not saved. {error}")

    before, after = st.columns(2)
    before.subheader("Before")
    before.text(result.original_answer)
    after.subheader("After")
    after.text(result.final_answer)
    if result.edits:
        sources = {p.id: p.text for p in aegis.retriever.passages}
        st.subheader("Corrections")
        for edit in result.edits:
            with st.expander(f"{edit.before} → {edit.after}"):
                st.caption(f"Source: {edit.evidence_id}")
                st.text(sources[edit.evidence_id])
    else:
        st.info("No sentence was changed.")

    st.subheader("Claims")
    for claim in result.claims:
        with st.expander(f"{MARKS[claim.label]}: {claim.text}"):
            for passage in claim.passages:
                marker = "Decided the label. " if passage.id == claim.evidence_id else ""
                st.caption(f"{marker}{passage.id}, similarity {passage.score:.2f}")
                st.text(passage.text)
    for edit in result.rejected_edits:
        st.warning(f"A proposed correction was dropped because it failed the same check: {edit.proposed}")

    seconds, calls, cost = st.columns(3)
    seconds.metric("Verification time", f"{sum(result.seconds.values()):.1f} s")
    calls.metric("Model calls", result.usage.calls)
    cost.metric("API cost", f"${result.usage.cost_usd:.4f}")


def show_results() -> None:
    runs = {p.parent.name: p for p in sorted((ROOT / "results").glob("*/metrics.json"))}
    if not runs:
        st.info("No evaluation has been run yet. See the README.")
        return
    names = list(runs)
    name = st.selectbox("Run", names, index=names.index("test-trained") if "test-trained" in names else 0)
    m = json.loads(runs[name].read_text())
    before, after, grounded = st.columns(3)
    before.metric("Before verification", f"{m['accuracy_before']:.1%}")
    after.metric("After verification", f"{m['accuracy_after']:.1%}", f"{m['accuracy_change'] * 100:+.1f} points")
    grounded.metric("Retrieval-augmented", f"{m['accuracy_grounded']:.1%}")
    st.markdown((runs[name].parent / "report.md").read_text())


def show_history() -> None:
    history = load_history()
    if history is None:
        st.info("Connect a Supabase database to keep a history of checks. See the README.")
        return
    try:
        rows = history.recent(st.session_state.visitor)
    except HistoryError as error:
        st.error(str(error))
        return
    if not rows:
        st.info("No checks saved in this visit yet.")
    for row in rows:
        flagged = sum(c["label"] != Label.SUPPORTED.value for c in row["claims"])
        with st.expander(f"{row['created_at'][:16].replace('T', ' ')} UTC: {row['question']}"):
            before, after = st.columns(2)
            before.caption("Before")
            before.text(row["original_answer"])
            after.caption("After")
            after.text(row["final_answer"])
            st.caption(f"Claims: {len(row['claims'])}. Flagged: {flagged}. {row['model']}, {row['seconds']:.1f} s")


if "visitor" not in st.session_state:
    st.session_state.visitor = str(uuid.uuid4())
if load_history():
    st.caption("Questions and answers are saved to a database. Please don't enter anything private.")

check, past, results = st.tabs(["Check an answer", "History", "Evaluation results"])
with check:
    show_check()
with past:
    show_history()
with results:
    show_results()
