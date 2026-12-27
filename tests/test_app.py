import streamlit as st
from streamlit.testing.v1 import AppTest

from aegis.labeling import LLMLabeler
from aegis.pipeline import TURN, Aegis

from .conftest import ScriptedLLM


def press(page, label):
    return next(b for b in page.button if b.label == label).click().run()


def test_page_checks_an_answer(monkeypatch, retriever):
    llm = ScriptedLLM(
        {"claims": [{"text": "The Eiffel Tower was completed in 1899.", "question": "When?", "sentence": 0}]},
        {"verdicts": [{"claim": 0, "label": "contradicted", "evidence_id": "eiffel"}]},
        {"statement": "It was completed in 1889."},
        {"verdicts": [{"claim": 0, "label": "supported", "evidence_id": "eiffel"}]},
    )
    aegis = Aegis(llm, retriever, LLMLabeler(llm), top_k=2)
    monkeypatch.setattr(Aegis, "from_settings", classmethod(lambda cls, settings: aegis))

    page = AppTest.from_file("../app.py", default_timeout=30).run()
    assert not page.exception
    page.text_input[0].set_value("When was the Eiffel Tower completed?")
    page.text_area[0].set_value("It was completed in 1899.")
    press(page, "Check answer")
    assert not page.exception
    assert "It was completed in 1889." in [t.value for t in page.text]
    assert "so it was corrected" in page.success[0].value
    assert page.expander[0].label.startswith("Evidence: ")

    press(page, "Oxygen")
    assert "oxygen" in page.text_input[0].value
    assert not page.success


def test_page_asks_to_wait_when_the_server_is_busy(monkeypatch):
    monkeypatch.setenv("AEGIS_MAX_WAIT_SECONDS", "0.01")
    page = AppTest.from_file("../app.py", default_timeout=30).run()
    with TURN:
        press(page, "Check answer")
    assert not page.exception
    assert "try again" in page.warning[0].value


def test_page_says_when_an_answer_could_not_be_confirmed(monkeypatch, retriever):
    llm = ScriptedLLM(
        {"claims": [{"text": "Krishna is Arjuna's father.", "question": "Who is Arjuna's father?", "sentence": 0}]},
        {"verdicts": [{"claim": 0, "label": "insufficient_evidence", "evidence_id": None}]},
        {"statement": None},
    )
    aegis = Aegis(llm, retriever, LLMLabeler(llm), top_k=2)
    monkeypatch.setattr(Aegis, "from_settings", classmethod(lambda cls, settings: aegis))
    st.cache_resource.clear()

    page = AppTest.from_file("../app.py", default_timeout=30).run()
    page.text_input[0].set_value("Who is Arjuna's father?")
    page.text_area[0].set_value("Krishna is Arjuna's father.")
    press(page, "Check answer")
    assert not page.exception
    assert "Not confirmed" in page.warning[0].value
    assert not page.success
