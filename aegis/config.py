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
    provider: str = "anthropic"  # "anthropic", "local" or "openvino"
    # Providers that visitors of the page may switch between, separated by commas. Empty
    # means only the one above. Every visitor's Claude checks are charged to your key.
    providers: str = ""
    model: str = "claude-opus-5-6"
    local_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    openvino_model: str = "OpenVINO/Qwen2.5-1.5B-Instruct-int4-ov"
    effort: str = "low"  # Claude only

    embedder: str = "sentence-transformers/all-MiniLM-L6-v2"
    corpus: str = str(ROOT / "data" / "corpus.jsonl")
    top_k: int = 4

    labeler: str = "llm"  # "llm" or "nli"
    nli_model: str = "cross-encoder/nli-deberta-v3-small"
    # Trained changes to nli_model, from training/. Leave empty to use nli_model
    # alone, with thresholds of 0.9.
    checker_weights: str = str(ROOT / "models" / "checker")
    support_threshold: float = 0.5
    contradict_threshold: float = 0.5

    max_wait_seconds: float = 120.0  # how long a request waits for others to finish

    @property
    def enabled_providers(self) -> set[str]:
        return {name.strip() for name in self.providers.split(",") if name.strip()} | {self.provider}

    def model_of(self, provider: str) -> str:
        return {"anthropic": self.model, "local": self.local_model, "openvino": self.openvino_model}[provider]

    @classmethod
    def from_env(cls) -> "Settings":
        values = {}
        for f in fields(cls):
            raw = os.environ.get(f"AEGIS_{f.name.upper()}")
            if raw is not None:
                values[f.name] = type(f.default)(raw)
        return cls(**values)
