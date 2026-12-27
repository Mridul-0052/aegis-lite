"""Pieces of HTML shared by the pages. Every text from a visitor, a model or a document is escaped here."""

from __future__ import annotations

from collections import Counter
from html import escape

import streamlit as st

from aegis.schemas import Label, Passage
from aegis.text import mark_changes


# Style name and wording, in the order of the chart, where amber keeps red and green apart.
STATUS = {
    Label.SUPPORTED: ("supported", "Supported"),
    Label.INSUFFICIENT: ("insufficient", "Insufficient evidence"),
    Label.CONTRADICTED: ("contradicted", "Contradicted"),
}

COPY = """<script>
document.querySelectorAll(".ae-copy").forEach((button) => {
  button.onclick = async () => {
    try { await navigator.clipboard.writeText(button.dataset.copy); button.textContent = "Copied"; }
    catch { button.textContent = "Select the text to copy it"; }
    setTimeout(() => { button.textContent = "Copy answer"; }, 2000);
  };
});
</script>"""


def heading(title: str, lead: str) -> None:
    st.title(title, anchor=False)
    st.html(f'<p class="ae-lead">{escape(lead)}</p>')


def icon(style: str) -> str:
    return f'<i class="ae-icon {style}" aria-hidden="true"></i>'


def badge(label: Label) -> str:
    style, name = STATUS[label]
    return f'<span class="ae-badge {style}">{icon(style)}{name}</span>'


def stat(name: str, value: str, note: str = "", label: Label | None = None) -> str:
    mark = icon(STATUS[label][0]) if label else ""
    small = f"<small>{escape(note)}</small>" if note else ""
    return f'<div class="ae-card ae-stat"><span>{mark}{escape(name)}</span><b>{escape(value)}</b>{small}</div>'


def stats(*cards: str) -> None:
    st.html(f'<div class="ae-grid">{"".join(cards)}</div>')


def claim_stats(counts: Counter[Label]) -> list[str]:
    return [stat(STATUS[label][1], str(counts[label]), label=label) for label in STATUS]


def distribution(counts: Counter[Label], title: str = "Claim status") -> None:
    """One bar split by status. The counts are written out below it, so color is never the only cue."""
    total = sum(counts.values())
    if not total:
        return
    segments, legend = [], []
    for label, (style, name) in STATUS.items():
        words = f"{name}: {counts[label]} of {total} ({counts[label] / total:.0%})"
        if counts[label]:
            segments.append(f'<i class="{style}" style="flex:{counts[label]}" title="{words}"></i>')
        legend.append(f'<span>{icon(style)}{words}</span>')
    st.html(
        f'<div class="ae-card"><h3>{escape(title)}</h3><div class="ae-split" aria-hidden="true">{"".join(segments)}</div>'
        f'<div class="ae-legend">{"".join(legend)}</div></div>'
    )


def answers(before: str, after: str, confirmed: bool) -> None:
    old, new = mark_changes(before, after)
    name = "Corrected answer" if before != after else "Answer confirmed, unchanged" if confirmed else "Answer unchanged, not confirmed"
    st.html(
        f"""<div class="ae-grid wide" style="--min:18rem">
        <div class="ae-card ae-answer"><h3>Original AI answer</h3><p>{old}</p></div>
        <div class="ae-card ae-answer final"><h3>{name}</h3><p>{new}</p>
        <button type="button" class="ae-copy" data-copy="{escape(after)}">Copy answer</button></div></div>{COPY}""",
        unsafe_allow_javascript=True,
    )


def source(passage: Passage) -> str:
    return (passage.title or passage.id).replace("_", " ")


def passages(items: list[Passage], notes: dict[str, str] | None = None) -> None:
    def block(p: Passage) -> str:
        note = f"<small>{escape(notes[p.id])}</small>" if notes and p.id in notes else ""
        return f'<div class="ae-passage">{note}<h4>{escape(source(p))}</h4><p>{escape(p.text)}</p></div>'

    st.html("".join(map(block, items)))


def bars(rows: list[tuple[str, float, bool]]) -> str:
    """Shares on one scale from 0 to 100%, each with its value beside it."""
    return '<div class="ae-bars">' + "".join(
        f'<span>{escape(name)}</span><div><i class="{"main" if main else ""}" title="{escape(name)}: {share:.1%}" '
        f'style="width:calc({share:.4f} * (100% - 4rem))"></i><b>{share:.1%}</b></div>'
        for name, share, main in rows
    ) + "</div>"
