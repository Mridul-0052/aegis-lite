import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from aegis.labeling import LLMLabeler
from aegis.pipeline import TURN, Aegis

from .conftest import ScriptedLLM


def press(page, label):
    return next(b for b in page.button if b.label == label).click().run()


def shown(page):
    """All custom HTML on the page as one string."""
    return " ".join(h.proto.body for h in page.get("html"))


def ask(page, question, answer):
    page.text_input[0].set_value(question)
    page.text_area[0].set_value(answer)
    return press(page, "Verify Answer")


@pytest.fixture
def open_page(monkeypatch, retriever):
    """Open the page with a scripted model behind it."""

    def start(*replies):
        llm = ScriptedLLM(*replies)
        aegis = Aegis(llm, retriever, LLMLabeler(llm), top_k=2)
        monkeypatch.setattr(Aegis, "from_settings", classmethod(lambda cls, settings: aegis))
        st.cache_resource.clear()
        return AppTest.from_file("../app.py", default_timeout=30).run()

    return start


CORRECTED = (
    {"claims": [{"text": "The Eiffel Tower was completed in 1899.", "question": "When?", "sentence": 0}]},
    {"verdicts": [{"claim": 0, "label": "contradicted", "evidence_id": "eiffel"}]},
    {"statement": "It was completed in 1889."},
    {"verdicts": [{"claim": 0, "label": "supported", "evidence_id": "eiffel"}]},
)


def test_page_corrects_an_answer_and_lists_it_in_the_history(open_page):
    page = open_page(*CORRECTED)
    assert not page.exception
    ask(page, "When was the Eiffel Tower completed?", "It was completed in 1899.")
    assert not page.exception
    assert "Corrected." in page.success[0].value
    assert "It was completed in 1889." in shown(page)
    assert "Disagrees with the claim and backs the correction" in shown(page)
    assert page.expander[0].label == "Evidence: Eiffel Tower"

    page.switch_page("dashboard/history.py").run()
    assert not page.exception
    assert page.expander[0].label == "When was the Eiffel Tower completed? · Corrected"

    page.switch_page("dashboard/verify.py").run()
    assert page.text_input[0].value == "When was the Eiffel Tower completed?"
    press(page, "Oxygen")
    assert "oxygen" in page.text_input[0].value
    assert not page.success


def test_page_asks_to_wait_when_the_server_is_busy(monkeypatch, open_page):
    monkeypatch.setenv("AEGIS_MAX_WAIT_SECONDS", "0.01")
    page = open_page()
    with TURN:
        press(page, "Verify Answer")
    assert not page.exception
    assert "try again" in page.warning[0].value


def test_page_says_when_an_answer_could_not_be_confirmed(open_page):
    page = open_page(
        {"claims": [{"text": "Krishna is Arjuna's father.", "question": "Who is Arjuna's father?", "sentence": 0}]},
        {"verdicts": [{"claim": 0, "label": "insufficient_evidence", "evidence_id": None}]},
        {"statement": None},
    )
    ask(page, "Who is Arjuna's father?", "Krishna is Arjuna's father. He was a king.")
    assert not page.exception
    assert "Not confirmed" in page.warning[0].value
    assert not page.success
    assert "He was a king." in [t.value for t in page.text]  # the sentence nobody checked is pointed out


def test_page_escapes_text_from_visitors_and_models(open_page):
    page = open_page(
        {"claims": [{"text": "<img src=x onerror=alert(1)>", "question": "What?", "sentence": 0}]},
        {"verdicts": [{"claim": 0, "label": "supported", "evidence_id": "eiffel"}]},
    )
    ask(page, "What?", '"><script>alert(1)</script>')
    assert not page.exception
    assert "<img" not in shown(page)
    assert "<script>alert" not in shown(page)


def test_checks_are_not_kept_when_the_visitor_turns_that_off(open_page):
    page = open_page(*CORRECTED)
    page.switch_page("dashboard/settings.py").run()
    page.toggle[0].set_value(False).run()
    page.switch_page("dashboard/verify.py").run()
    ask(page, "When was the Eiffel Tower completed?", "It was completed in 1899.")
    page.switch_page("dashboard/history.py").run()
    assert "Nothing here yet" in page.info[0].value


def test_a_provider_that_is_not_enabled_cannot_be_used(monkeypatch, open_page):
    monkeypatch.setenv("AEGIS_PROVIDER", "openvino")
    page = open_page()
    page.sidebar.selectbox[0].set_value("anthropic").run()
    assert next(b for b in page.button if b.label == "Verify Answer").disabled
    monkeypatch.setenv("AEGIS_PROVIDERS", "openvino,anthropic")
    page.run()
    assert not next(b for b in page.button if b.label == "Verify Answer").disabled


@pytest.mark.parametrize("mode", ["test", "test-grounded"])
def test_evaluation_page_shows_the_saved_results(open_page, mode):
    page = open_page()
    page.switch_page("dashboard/evaluation.py").run()
    page.segmented_control[0].set_value(mode).run()
    assert not page.exception
    assert ("57.4%" if mode == "test" else "81.8%") in shown(page)
