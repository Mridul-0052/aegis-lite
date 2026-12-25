import re

import numpy as np
import pytest

from aegis.llm import LLM, LLMError
from aegis.retrieval import Retriever
from aegis.schemas import Passage, Usage


class WordEmbedder:
    """Bag of words over a hashed vocabulary. Deterministic, no download."""

    size = 512

    def encode(self, texts, **kwargs):
        vectors = np.zeros((len(texts), self.size), dtype="float32")
        for row, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                vectors[row, sum(ord(c) * 31**i for i, c in enumerate(word)) % self.size] += 1
        return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)


class ScriptedLLM(LLM):
    """Returns queued replies, and records the prompts it was given."""

    name = "scripted"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []

    def complete(self, system, user, schema):
        self.prompts.append(user)
        if not self.replies:
            raise LLMError("no scripted reply left")
        usage = Usage(calls=1, input_tokens=10, output_tokens=5, cost_usd=0.001)
        return schema.model_validate(self.replies.pop(0)), usage


@pytest.fixture(autouse=True)
def no_database(monkeypatch):
    """Keep tests away from a real database configured in .env."""
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_SECRET_KEY", raising=False)


@pytest.fixture
def passages():
    return [
        Passage(id="eiffel", title="Eiffel Tower", text="The Eiffel Tower in Paris was completed in 1889."),
        Passage(id="louvre", title="Louvre", text="The Louvre museum opened in 1793."),
        Passage(id="nile", title="Nile", text="The Nile river flows north through Egypt."),
    ]


@pytest.fixture
def retriever(passages):
    return Retriever(passages, WordEmbedder())
