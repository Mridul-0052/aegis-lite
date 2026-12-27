"""Main page: ask, check, and inspect the evidence."""

import ctypes
import logging
import sys
from collections import Counter
from datetime import datetime, timezone
from html import escape

import streamlit as st

from aegis.config import Settings
from aegis.history import HistoryError, to_row
from aegis.llm import LLMError
from aegis.pipeline import TURN
from aegis.schemas import CheckedClaim, Edit, Label, Passage, RejectedEdit, Verification
from aegis.text import split_sentences
from dashboard import parts
from dashboard.state import EXAMPLES, load, load_history, topics, use_example

MAX_QUESTION, MAX_ANSWER = 300, 400

STAGES = {
    "answer": "Answering from the model's memory",
    "extract": "Splitting the answer into claims",
    "retrieve": "Searching the documents",
    "label": "Comparing each claim with the evidence",
    "correct": "Looking up what the documents say instead",
}


def free_memory() -> None:
    """Hand unused memory back to the system. Without this, a free server fills up after a few checks."""
    if sys.platform == "linux":
        ctypes.CDLL(None).malloc_trim(0)


def ask() -> None:
    enabled = st.session_state.provider in Settings.from_env().enabled_providers
    with st.container(key="ask"):
        with st.form("check"):
            question = st.text_input(
                "Question", key="question", max_chars=MAX_QUESTION, placeholder="What do you want to know?", persist_state="session"
            )
            answer = st.text_area(
                "AI answer to verify (optional)",
                key="answer",
                max_chars=MAX_ANSWER,
                placeholder="Paste an answer, or leave this empty and the model will answer first",
                persist_state="session",
            )
            submitted = st.form_submit_button("Verify Answer", type="primary", icon=":material/verified_user:", disabled=not enabled)
    if not enabled:
        st.warning("The chosen model provider is not enabled on this server. Pick another one in the sidebar.")
    with st.container(horizontal=True, vertical_alignment="center"):
        st.caption("Try an example:", width="content")
        for name, *example in EXAMPLES:
            st.button(name, on_click=use_example, args=example)
        if names := topics():
            with st.popover(f"{len(names)} topics covered", icon=":material/menu_book:", type="tertiary"):
                st.caption("Answers about anything else can't be confirmed.")
                st.text(", ".join(names))
    notice, result = st.container(), st.empty()
    if submitted:
        st.session_state.pop("result", None)
        result.empty()  # otherwise the last result stays on screen, looking like the new one
        with notice:
            start(question.strip(), answer.strip())
    with result.container():
        if found := st.session_state.get("result"):
            show_result(*found)
        elif not submitted:
            show_empty()


def start(question: str, answer: str) -> None:
    if question:
        run_check(question, answer)
    else:
        st.warning("Enter a question first.")


def run_check(question: str, answer: str) -> None:
    with st.spinner("Waiting for another visitor's check to finish"):
        ready = TURN.acquire(timeout=Settings.from_env().max_wait_seconds)
    if not ready:
        st.warning("Too many people are checking answers right now. Please try again in a minute.")
        return
    area = st.empty()
    try:
        with area.status("Loading the model and documents. The first time can take a few minutes.") as status:

            def stage(name: str) -> None:
                status.update(label=f"{STAGES[name]}…")

            aegis = load(st.session_state.provider)
            if not answer:
                stage("answer")
                answer, _ = aegis.answer(question)
            result = aegis.verify(question, answer, st.session_state.top_k, stage)
    except LLMError as error:
        logging.getLogger(__name__).warning("Check failed: %s", error)
        area.error("The model could not read that answer. Please try again, or shorten it.")
        return
    finally:
        free_memory()
        TURN.release()
    area.empty()
    if st.session_state.keep:
        remember(result, aegis.llm.name)
    used = {edit.evidence_id for edit in result.edits}
    st.session_state.result = result, {p.id: p for p in aegis.retriever.passages if p.id in used}


def remember(result: Verification, model: str) -> None:
    history = load_history()
    if history is None:
        now = datetime.now(timezone.utc).isoformat()
        st.session_state.checks.insert(0, {"created_at": now, **to_row(result, model)})
        return
    try:
        history.save(result, model, st.session_state.visitor)
    except HistoryError as error:
        st.warning(f"This check was not saved. {error}")


def explain(claim: CheckedClaim, deciding: Passage | None, edit: Edit | None, rejected: RejectedEdit | None) -> str:
    """Say why a claim got its label and what was done, from the recorded result only."""
    where = f'The passage from "{parts.source(deciding)}"' if deciding else "A passage"
    if claim.label is Label.SUPPORTED:
        return f"{where} backs this claim."
    if claim.label is Label.CONTRADICTED:
        why = f"The claim checker judged that {where[0].lower()}{where[1:]} disagrees with this claim."
    else:
        why = "None of the passages found settles this claim."
    if edit:
        return f"{why} The model then looked up the answer in the documents, and the new statement passed the same check."
    if claim.label is Label.CONTRADICTED:
        why += " It can misjudge a passage about something else, so read the evidence."
    if rejected:
        return f'{why} A correction was proposed but dropped, because it failed the same check: "{rejected.proposed}"'
    return f"{why} No replacement was found in the documents, so the wording was left as it was."


def show_claim(number: int, claim: CheckedClaim, edit: Edit | None, rejected: RejectedEdit | None, sources: dict[str, Passage]) -> None:
    deciding = next((p for p in claim.passages if p.id == claim.evidence_id), None)
    fix = f'<p class="fix"><b>Corrected to:</b> {escape(edit.after)}</p>' if edit else ""
    with st.container(border=True, key=f"claim-{number}"):
        st.html(
            f'<div class="ae-claim">{parts.badge(claim.label)}<p>{escape(claim.text)}</p>{fix}'
            f'<p class="why">{escape(explain(claim, deciding, edit, rejected))}</p></div>'
        )
        # The passage that decided the label, then the one behind the correction. Often they are the same.
        notes = {}
        if deciding:
            notes[deciding.id] = "Backs the claim" if claim.label is Label.SUPPORTED else "Disagrees with the claim"
        if edit:
            same = deciding and deciding.id == edit.evidence_id
            notes[edit.evidence_id] = f"{notes[deciding.id]} and backs the correction" if same else "Backs the correction"
        evidence = {p.id: p for p in (deciding, sources.get(edit.evidence_id) if edit else None) if p}
        if evidence:
            names = ", ".join(dict.fromkeys(map(parts.source, evidence.values())))
            with st.expander(f"Evidence: {names}", expanded=edit is not None, icon=":material/article:"):
                parts.passages(list(evidence.values()), notes)
        others = [p for p in claim.passages if p.id not in evidence]
        if others:
            with st.expander(f"Other passages compared ({len(others)})", icon=":material/library_books:"):
                parts.passages(others)


def show_result(result: Verification, sources: dict[str, Passage]) -> None:
    counts = Counter(claim.label for claim in result.claims)
    flagged = len(result.claims) - counts[Label.SUPPORTED]
    left = flagged - len(result.edits)
    if result.edits and left:
        st.warning(f"**Partly corrected.** {left} flagged claim{'s' if left > 1 else ''} could not be corrected, so check the answer yourself.")
    elif result.edits:
        st.success("**Corrected.** The documents did not back part of this answer.", icon=":material/edit:")
    elif flagged:
        st.warning("**Not confirmed.** This answer may be wrong. No correction passed the check, so it was left as it is.")
    elif result.claims:
        st.success("**Confirmed.** The documents back every claim that was found, so nothing was changed.", icon=":material/check:")
    else:
        st.info("No factual claim was found in this answer, so there was nothing to check.")
    parts.answers(result.original_answer, result.final_answer, bool(result.claims) and not flagged)
    if not result.claims:
        return

    parts.stats(
        parts.stat("Claims checked", str(len(result.claims))),
        *parts.claim_stats(counts),
        parts.stat("Verification time", f"{sum(result.seconds.values()):.1f} s"),
    )
    if len(result.claims) > 1:
        parts.distribution(counts)
    st.subheader("Claims and evidence", anchor=False)
    edits = {(edit.sentence, edit.before): edit for edit in result.edits}
    for number, claim in enumerate(result.claims):
        edit = edits.get((claim.sentence, claim.text))
        # A dropped correction only records its sentence, so it is tied to a claim when that is unambiguous.
        alone = sum(c.sentence == claim.sentence and c.label is not Label.SUPPORTED for c in result.claims) == 1
        rejected = next((r for r in result.rejected_edits if r.sentence == claim.sentence), None) if alone and not edit else None
        show_claim(number, claim, edit, rejected, sources)
    covered = {claim.sentence for claim in result.claims}
    if missed := [s for i, s in enumerate(split_sentences(result.original_answer)) if i not in covered]:
        with st.container(border=True, key="claim-missed"):
            st.markdown("**Not checked.** The model found no claim in this part of the answer:")
            st.text(" ".join(missed))
    calls = f"{result.usage.calls} model call{'s' if result.usage.calls != 1 else ''}"
    st.caption(f"Used {calls}. API cost: {result.usage.cost_usd:.4f} USD. Labels come from a claim checker that can be wrong.")


def show_empty() -> None:
    st.html(
        """<div class="ae-card"><h3>Your result will appear here</h3><div class="ae-steps ae-grid wide" style="--min:15rem;gap:1.25rem">
        <div><b>Claims</b>The answer is split into single facts.</div>
        <div><b>Evidence</b>Each fact is compared with the closest passages in the documents.</div>
        <div><b>Correction</b>Only facts that fail are replaced, and each replacement must pass the same check.</div></div></div>"""
    )


parts.heading("AI Answer Verification", "Verify AI responses with evidence you can inspect.")
ask()
