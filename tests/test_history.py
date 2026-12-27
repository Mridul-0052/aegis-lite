from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from postgrest.exceptions import APIError

from aegis.history import History, HistoryError, build_history
from aegis.labeling import LLMLabeler
from aegis.pipeline import Aegis
from aegis.schemas import CheckedClaim, Label, Passage, Usage, Verification
from api import app, get_aegis, get_history

from .conftest import ScriptedLLM


class FakeTable:
    """Records the insert, or raises the given error."""

    def __init__(self, error=None):
        self.error = error
        self.inserted = []

    def table(self, name):
        assert name == "checks"
        return self

    def insert(self, row, returning):
        self.inserted.append(row)
        return self

    def select(self, columns):
        return self

    def eq(self, column, value):
        self.filter = (column, value)
        return self

    def order(self, column, desc):
        return self

    def limit(self, n):
        return self

    def execute(self):
        if self.error:
            raise self.error
        return SimpleNamespace(data=[])


RESULT = Verification(
    question="q",
    original_answer="a",
    final_answer="b",
    claims=[
        CheckedClaim(
            text="c", question="c?", sentence=0, label=Label.SUPPORTED, evidence_id="1", passages=[Passage(id="1", text="long")]
        )
    ],
    usage=Usage(cost_usd=0.5),
    seconds={"extract": 1.0, "label": 0.5},
)


def test_saved_row_leaves_out_passage_text():
    table = FakeTable()
    History(table).save(RESULT, "some-model", "visitor-1")
    [row] = table.inserted
    assert row["visitor"] == "visitor-1"
    assert row["seconds"] == 1.5 and row["cost_usd"] == 0.5 and row["model"] == "some-model"
    assert row["claims"][0]["evidence_id"] == "1"
    assert "passages" not in row["claims"][0]


def test_visitors_only_get_their_own_checks():
    table = FakeTable()
    History(table).recent("visitor-1")
    assert table.filter == ("visitor", "visitor-1")


@pytest.mark.parametrize("error", [httpx.ConnectError("down"), APIError({"message": "denied"})])
def test_database_errors_are_wrapped(error):
    with pytest.raises(HistoryError):
        History(FakeTable(error)).save(RESULT, "m")


def test_history_is_optional_but_not_half_configured(monkeypatch):
    assert build_history() is None
    monkeypatch.setenv("SUPABASE_URL", "https://example.supabase.co")
    with pytest.raises(ValueError):
        build_history()


@pytest.mark.parametrize("error", [None, httpx.ConnectError("down")])
def test_api_answers_even_when_saving_fails(retriever, error):
    table = FakeTable(error)
    llm = ScriptedLLM({"claims": []})
    app.dependency_overrides[get_aegis] = lambda: Aegis(llm, retriever, LLMLabeler(llm))
    app.dependency_overrides[get_history] = lambda: History(table)
    try:
        response = TestClient(app).post("/verify", json={"question": "q", "answer": "a"})
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 200
    assert len(table.inserted) == 1
