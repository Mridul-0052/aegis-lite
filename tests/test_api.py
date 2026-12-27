from fastapi.testclient import TestClient

from aegis.labeling import LLMLabeler
from aegis.pipeline import TURN, Aegis
from api import app, get_aegis

from .conftest import ScriptedLLM

CLAIMS = {"claims": [{"text": "The Eiffel Tower was completed in 1889.", "question": "When?", "sentence": 0}]}
SUPPORTED = {"verdicts": [{"claim": 0, "label": "supported", "evidence_id": "eiffel"}]}


def client(retriever, *replies):
    llm = ScriptedLLM(*replies)
    app.dependency_overrides[get_aegis] = lambda: Aegis(llm, retriever, LLMLabeler(llm), top_k=2)
    return TestClient(app)


def test_verify_a_given_answer(retriever):
    response = client(retriever, CLAIMS, SUPPORTED).post(
        "/verify", json={"question": "When was the Eiffel Tower completed?", "answer": "In 1889."}
    )
    assert response.status_code == 200
    assert response.json()["claims"][0]["label"] == "supported"
    assert response.json()["usage"]["calls"] == 2


def test_verify_generates_a_missing_answer(retriever):
    response = client(retriever, {"answer": "In 1889."}, CLAIMS, SUPPORTED).post("/verify", json={"question": "When?"})
    assert response.json()["original_answer"] == "In 1889."
    assert response.json()["usage"]["calls"] == 3


def test_bad_input_and_model_failure(retriever):
    api = client(retriever)
    assert api.post("/verify", json={"question": ""}).status_code == 422
    assert api.post("/verify", json={"question": "q", "answer": "a"}).status_code == 502


def test_busy_server_says_so(retriever, monkeypatch):
    monkeypatch.setenv("AEGIS_MAX_WAIT_SECONDS", "0.01")
    with TURN:
        response = client(retriever).post("/verify", json={"question": "When?", "answer": "In 1889."})
    assert response.status_code == 503
