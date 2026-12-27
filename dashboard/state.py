"""What the pages share: settings, the loaded models, and the visitor's session."""

from __future__ import annotations

import json
import uuid
from dataclasses import replace
from pathlib import Path

import streamlit as st

from aegis.config import Settings
from aegis.history import History, build_history
from aegis.pipeline import Aegis

PROVIDERS = {
    "openvino": "Open model, compressed",
    "local": "Open model, full size",
    "anthropic": "Claude",
}

# Button text, question, answer. The answers are wrong in places, except one.
EXAMPLES = [
    (
        "Nikola Tesla",
        "Who was Nikola Tesla?",
        "Nikola Tesla was an inventor. Nikola Tesla was born in Germany. Nikola Tesla died in New York City in 1943.",
    ),
    ("Oxygen", "What is oxygen?", "Oxygen has the atomic number 6. Oxygen is a chemical element with the symbol O."),
    ("A right answer", "When did the Black Death reach England?", "The Black Death reached England in 1348."),
    ("Bohemond's nephew", "What was the name of Bohemond's nephew?", "Bohemond's nephew was Hannibal."),
]


# Two models do not fit in the memory of a free server, so only the last one used is kept.
@st.cache_resource(show_spinner=False, max_entries=1)
def load(provider: str) -> Aegis:
    return Aegis.from_settings(replace(Settings.from_env(), provider=provider))


@st.cache_resource
def load_history() -> History | None:
    return build_history()


@st.cache_data
def topics() -> list[str]:
    """Article titles in the documents. Empty for a folder of plain files, whose names say little."""
    path = Path(Settings.from_env().corpus)
    if path.suffix != ".jsonl":
        return []
    rows = map(json.loads, path.read_text(encoding="utf-8").splitlines())
    return sorted({row.get("title", "").replace("_", " ") for row in rows} - {""})


def start_session() -> None:
    state = st.session_state
    if "visitor" in state:
        return
    settings = Settings.from_env()
    state.visitor = str(uuid.uuid4())
    state.checks = []  # this visit's history when no database is connected
    state.provider = settings.provider
    state.top_k = settings.top_k
    state.keep = True
    use_example(*EXAMPLES[0][1:])


def use_example(question: str, answer: str) -> None:
    st.session_state.question, st.session_state.answer = question, answer
    st.session_state.pop("result", None)
