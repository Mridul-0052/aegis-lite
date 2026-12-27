"""Demo page. Run with: streamlit run app.py"""

import ctypes
import json
import logging
import sys
import uuid
from pathlib import Path

import streamlit as st

from aegis.config import ROOT, Settings
from aegis.history import History, HistoryError, build_history
from aegis.llm import LLMError
from aegis.pipeline import TURN, Aegis
from aegis.schemas import CheckedClaim, Edit, Label, Passage, Verification
from aegis.text import mark_changes

REPOSITORY = "https://github.com/Mridul-0052/aegis-lite"

BADGES = {
    Label.SUPPORTED: ("Supported", ":material/check:", "green"),
    Label.CONTRADICTED: ("Contradicted", ":material/close:", "red"),
    Label.INSUFFICIENT: ("Not enough evidence", ":material/question_mark:", "orange"),
}

# Button text, question, answer. Each answer is wrong except the last.
EXAMPLES = [
    ("Warsaw's river", "Which river does Warsaw stand on?", "Warsaw is the capital of Poland. Warsaw stands on the Danube river."),
    ("Bohemond's nephew", "What was the name of Bohemond's nephew?", "Bohemond's nephew was Hannibal."),
    ("Oxygen", "What is the atomic number of oxygen?", "The atomic number of oxygen is 6."),
    ("A right answer", "When did the Black Death reach England?", "The Black Death reached England in 1348."),
]

RUNS = {
    "test-trained": "Answers from memory, trained checker",
    "test-published": "Answers from memory, published checker",
    "test-grounded-trained": "Answers with documents, trained checker",
    "test-grounded-published": "Answers with documents, published checker",
}

MAX_QUESTION, MAX_ANSWER = 300, 400

st.set_page_config(page_title="AEGIS Lite", page_icon="🛡️")
with st.container(horizontal=True, vertical_alignment="center"):
    st.title("AEGIS Lite", anchor=False)
    st.link_button("Code on GitHub", REPOSITORY, icon=":material/code:")
st.markdown("Checks each factual claim in an AI answer against documents, and corrects only the sentences that fail.")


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


def use_example(question: str, answer: str) -> None:
    st.session_state.question, st.session_state.answer = question, answer
    st.session_state.pop("result", None)


def show_check() -> None:
    st.caption("Try an example, or write your own.")
    with st.container(horizontal=True):
        for name, question, answer in EXAMPLES:
            st.button(name, on_click=use_example, args=(question, answer))
    with st.form("check"):
        question = st.text_input("Question", key="question", max_chars=MAX_QUESTION)
        answer = st.text_area(
            "Answer to check", key="answer", placeholder="Leave empty to have the model answer first", max_chars=MAX_ANSWER
        )
        submitted = st.form_submit_button("Check answer", type="primary")
    if submitted and question.strip():
        st.session_state.pop("result", None)
        run_check(question, answer)
    if result := st.session_state.get("result"):
        show_result(*result)


def run_check(question: str, answer: str) -> None:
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
    used = {edit.evidence_id for edit in result.edits}
    st.session_state.result = result, {p.id: p for p in aegis.retriever.passages if p.id in used}


def show_answers(before: str, after: str, confirmed: bool) -> None:
    old, new = mark_changes(before, after)
    st.html(
        f"""<style>
        .answers {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(16rem, 1fr)); gap: 1rem; }}
        .answers div {{ border: 1px solid #2d3748; border-radius: .5rem; padding: 1rem 1.25rem; }}
        .answers h4 {{ margin: 0 0 .5rem; padding: 0; font-size: .875rem; font-weight: 600; color: #a3afc2; }}
        .answers p {{ margin: 0; font-size: 1.125rem; line-height: 1.6; overflow-wrap: anywhere; }}
        .answers mark {{ color: inherit; border-radius: .25rem; padding: .1rem .25rem; }}
        .answers .removed {{ background: #6b2530; text-decoration: line-through; }}
        .answers .added {{ background: #1c5a3f; }}
        </style>
        <div class="answers"><div><h4>Original answer</h4><p>{old}</p></div>
        <div><h4>{'Checked answer' if confirmed else 'Unchanged, not confirmed'}</h4><p>{new}</p></div></div>"""
    )


def source(passage: Passage) -> str:
    return (passage.title or passage.id).replace("_", " ")


def show_claim(claim: CheckedClaim, edit: Edit | None, sources: dict[str, Passage]) -> None:
    name, icon, color = BADGES[claim.label]
    with st.container(border=True):
        st.badge(name, icon=icon, color=color)
        st.text(claim.text)
        deciding = next((p for p in claim.passages if p.id == claim.evidence_id), None)
        if edit:
            st.caption("Corrected to")
            st.text(edit.after)
            deciding = sources[edit.evidence_id]
        if deciding:
            with st.expander(f"Evidence: {source(deciding)}"):
                st.text(deciding.text)
        others = [p for p in claim.passages if not deciding or p.id != deciding.id]
        if others:
            with st.expander(f"Other passages compared ({len(others)})"):
                for passage in others:
                    st.caption(f"{source(passage)}, similarity {passage.score:.2f}")
                    st.text(passage.text)


def show_result(result: Verification, sources: dict[str, Passage]) -> None:
    flagged = sum(claim.label is not Label.SUPPORTED for claim in result.claims)
    if result.edits:
        st.success("The documents did not back part of this answer, so it was corrected.", icon=":material/edit:")
    elif flagged:
        st.warning(
            "**Not confirmed.** The documents don't settle this answer, so it may be wrong. It was left as it is. "
            "See the topics covered under How it works."
        )
    elif result.claims:
        st.success("The documents back every claim, so nothing was changed.", icon=":material/check:")
    else:
        st.info("No factual claim was found in this answer.")
    show_answers(result.original_answer, result.final_answer, bool(result.edits) or not flagged)

    if result.claims:
        st.subheader("Claims", anchor=False)
    edits = {(edit.sentence, edit.before): edit for edit in result.edits}
    for claim in result.claims:
        show_claim(claim, edits.get((claim.sentence, claim.text)), sources)
    for edit in result.rejected_edits:
        st.warning(f"A proposed correction was dropped because it failed the same check: {edit.proposed}")
    calls = f"{result.usage.calls} model call{'s' if result.usage.calls != 1 else ''}"
    st.caption(f"Checked in {sum(result.seconds.values()):.1f} s with {calls}. API cost: {result.usage.cost_usd:.4f} USD.")


def show_results() -> None:
    runs = {name: ROOT / "results" / name / "metrics.json" for name in RUNS}
    runs = {name: path for name, path in runs.items() if path.exists()}
    if not runs:
        st.info("No evaluation has been run yet. See the README.")
        return
    name = st.selectbox("Test run", list(runs), format_func=RUNS.get)
    m = json.loads(runs[name].read_text())
    st.markdown(f"Share of **{m['questions']} unseen questions** answered correctly:")
    before, after, grounded = st.columns(3)
    before.metric("Before checking", f"{m['accuracy_before']:.1%}")
    after.metric("After checking", f"{m['accuracy_after']:.1%}", f"{m['accuracy_change'] * 100:+.1f} points")
    if "grounded" not in name:
        grounded.metric("Given the documents first", f"{m['accuracy_grounded']:.1%}")
    with st.expander("Full report"):
        st.markdown((runs[name].parent / "report.md").read_text())


@st.cache_data
def topics() -> list[str]:
    """Article titles in the documents. Empty for a folder of plain files, whose names say little."""
    path = Path(Settings.from_env().corpus)
    if path.suffix != ".jsonl":
        return []
    rows = map(json.loads, path.read_text(encoding="utf-8").splitlines())
    return sorted({row.get("title", "").replace("_", " ") for row in rows} - {""})


def show_method() -> None:
    st.markdown(
        """1. **Answer.** A language model answers from memory, or you supply an answer.
2. **Extract.** The answer is split into single factual claims.
3. **Retrieve.** The closest passages are found for each claim.
4. **Label.** Each claim is marked as supported, contradicted or lacking evidence.
5. **Correct.** For each failed claim, the model looks up what the documents say. The new statement must pass the same check, or it is dropped.

It can only check what its documents cover. It also makes mistakes: it can miss a wrong claim, and some corrections are wrong."""
    )
    if names := topics():
        st.subheader("Topics covered", anchor=False)
        st.text(", ".join(names))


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
        with st.expander(row["question"]):
            show_answers(row["original_answer"], row["final_answer"], row["original_answer"] != row["final_answer"] or not flagged)
            when = row["created_at"][:16].replace("T", " ")
            st.caption(f"{when} UTC. Claims: {len(row['claims'])}. Flagged: {flagged}. {row['seconds']:.1f} s.")


if "visitor" not in st.session_state:
    st.session_state.visitor = str(uuid.uuid4())
    use_example(*EXAMPLES[0][1:])
if load_history():
    st.caption("Questions and answers are saved to a database. Please don't enter anything private.")

check, past, results, method = st.tabs(["Check an answer", "History", "Test results", "How it works"])
with check:
    show_check()
with past:
    show_history()
with results:
    show_results()
with method:
    show_method()
