from types import SimpleNamespace

import pytest

from aegis.config import Settings
from aegis.llm import AnthropicLLM, LLMError, build_llm, parse_json
from aegis.pipeline import Answer


def test_parse_json_ignores_fences_and_chatter():
    assert parse_json('Sure!\n```json\n{"answer": "a } b"}\n```\nDone', Answer).answer == "a } b"


@pytest.mark.parametrize("text", ["no json", '{"answer": ', '{"other": 1}'])
def test_parse_json_rejects_unusable_text(text):
    with pytest.raises(LLMError):
        parse_json(text, Answer)


def claude(monkeypatch, response):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    llm = AnthropicLLM("claude-opus-5-6")
    calls = []

    def parse(**kwargs):
        calls.append(kwargs)
        return response

    llm._client = SimpleNamespace(messages=SimpleNamespace(parse=parse))
    return llm, calls


def test_claude_cost_and_request(monkeypatch):
    usage = SimpleNamespace(input_tokens=1000, output_tokens=100)
    response = SimpleNamespace(stop_reason="end_turn", parsed_output=Answer(answer="x"), usage=usage)
    llm, calls = claude(monkeypatch, response)
    result, used = llm.complete("s", "u", Answer)
    assert result.answer == "x"
    assert used.cost_usd == pytest.approx(0.006)
    assert calls[0]["output_format"] is Answer


def test_claude_refusal_is_an_error(monkeypatch):
    response = SimpleNamespace(stop_reason="refusal", parsed_output=None, usage=None)
    llm, _ = claude(monkeypatch, response)
    with pytest.raises(LLMError, match="refusal"):
        llm.complete("s", "u", Answer)


def test_unknown_provider_and_unpriced_model():
    with pytest.raises(ValueError):
        build_llm(Settings(provider="other"))
    with pytest.raises(ValueError, match="price"):
        AnthropicLLM("unknown-model")


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("AEGIS_TOP_K", "7")
    monkeypatch.setenv("AEGIS_CONTRADICT_THRESHOLD", "0.9")
    settings = Settings.from_env()
    assert (settings.top_k, settings.contradict_threshold) == (7, 0.9)
