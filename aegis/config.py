"""Settings. Every field can be overridden with an AEGIS_<NAME> environment variable."""

from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    provider: str = "anthropic"  # "anthropic" or "local"
    model: str = "claude-opus-5-6"
    local_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    effort: str = "low"  # Claude only

    embedder: str = "sentence-transformers/all-MiniLM-L6-v2"
    corpus: str = str(ROOT / "data" / "corpus.jsonl")
    top_k: int = 4

    labeler: str = "llm"  # "llm" or "nli"
    nli_model: str = "cross-encoder/nli-deberta-v3-small"
    support_threshold: float = 0.9
    contradict_threshold: float = 0.9

    @classmethod
    def from_env(cls) -> "Settings":
        values = {}
        for f in fields(cls):
            raw = os.environ.get(f"AEGIS_{f.name.upper()}")
            if raw is not None:
                values[f.name] = type(f.default)(raw)
        return cls(**values)
