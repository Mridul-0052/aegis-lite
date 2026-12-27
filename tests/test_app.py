from streamlit.testing.v1 import AppTest

from aegis.labeling import LLMLabeler
from aegis.pipeline import TURN, Aegis

from .conftest import ScriptedLLM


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
    page.button[0].click().run()
    assert not page.exception
    assert "It was completed in 1889." in [t.value for t in page.text]
    assert "1899. → It was completed in 1889." in page.expander[0].label
    assert "Contradicted" in page.expander[1].label


def test_page_asks_to_wait_when_the_server_is_busy(monkeypatch):
    monkeypatch.setenv("AEGIS_MAX_WAIT_SECONDS", "0.01")
    page = AppTest.from_file("../app.py", default_timeout=30).run()
    with TURN:
        page.button[0].click().run()
    assert not page.exception
    assert "try again" in page.warning[0].value
