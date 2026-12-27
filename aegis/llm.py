"""Language model providers behind one small interface.

A provider implements ``complete(system, user, schema)`` and returns the parsed
object with the tokens it used. Add a provider by subclassing ``LLM``.
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from .config import Settings
from .schemas import Usage

T = TypeVar("T", bound=BaseModel)

# USD per million tokens (input, output). Checked December 2026.
PRICES = {
    "claude-opus-5-6": (4.00, 20.00),
    "claude-sonnet-5-6": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}


class LLMError(RuntimeError):
    """The model gave no usable output."""


class LLM(ABC):
    name: str

    @abstractmethod
    def complete(self, system: str, user: str, schema: type[T]) -> tuple[T, Usage]: ...


class AnthropicLLM(LLM):
    def __init__(self, model: str, effort: str = "low"):
        import anthropic

        if model not in PRICES:
            raise ValueError(f"Add a price for {model} to aegis/llm.py so that cost is reported correctly.")
        self.name = model
        self.effort = effort
        self._anthropic = anthropic
        self._client = anthropic.Anthropic()

    def complete(self, system: str, user: str, schema: type[T]) -> tuple[T, Usage]:
        # No fallback model is configured: an evaluation must not silently mix models.
        try:
            response = self._client.messages.parse(
                model=self.name,
                max_tokens=16000,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config={"effort": self.effort},
                output_format=schema,
            )
        except ValidationError as error:
            raise LLMError(f"{self.name} returned output that does not match the schema") from error
        except self._anthropic.APIError as error:
            raise LLMError(f"{self.name} request failed: {error}") from error
        if response.stop_reason != "end_turn" or response.parsed_output is None:
            raise LLMError(f"{self.name} gave no usable output: {response.stop_reason}")

        price_in, price_out = PRICES[self.name]
        tokens_in, tokens_out = response.usage.input_tokens, response.usage.output_tokens
        return response.parsed_output, Usage(
            calls=1,
            input_tokens=tokens_in,
            output_tokens=tokens_out,
            cost_usd=(tokens_in * price_in + tokens_out * price_out) / 1_000_000,
        )


class LocalLLM(LLM):
    """An open-weights instruct model run in process with transformers. No API cost."""

    def __init__(self, model: str, max_new_tokens: int = 300):
        import torch
        import xgrammar.contrib.hf
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = model
        self.max_new_tokens = max_new_tokens
        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(model)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model = AutoModelForCausalLM.from_pretrained(model, dtype="auto").to(device).eval()
        self._xgrammar = xgrammar
        vocabulary = xgrammar.TokenizerInfo.from_huggingface(
            self._tokenizer, vocab_size=self._model.config.vocab_size
        )
        self._grammars = xgrammar.GrammarCompiler(vocabulary)

    def complete(self, system: str, user: str, schema: type[T]) -> tuple[T, Usage]:
        messages = [
            {"role": "system", "content": f"{system}\nReply with one JSON object and nothing else."},
            {"role": "user", "content": user},
        ]
        prompt = self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
        # Small models drift out of JSON, so decoding is limited to text that fits the schema.
        grammar = self._grammars.compile_json_schema(schema, any_whitespace=False)
        constraint = self._xgrammar.contrib.hf.LogitsProcessor(grammar)
        with self._torch.inference_mode():
            output = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                logits_processor=[constraint],
            )
        new_tokens = output[0, inputs["input_ids"].shape[1] :]
        text = self._tokenizer.decode(new_tokens, skip_special_tokens=True)
        usage = Usage(calls=1, input_tokens=inputs["input_ids"].shape[1], output_tokens=len(new_tokens))
        return parse_json(text, schema), usage


class OpenVinoLLM(LLM):
    """The same open model compressed to 4 bits, for small servers without a GPU."""

    def __init__(self, model: str, max_new_tokens: int = 800):
        import openvino_genai
        import xgrammar
        from huggingface_hub import snapshot_download

        self.name = model
        self.max_new_tokens = max_new_tokens
        self._genai = openvino_genai
        self._xgrammar = xgrammar
        self._pipeline = openvino_genai.LLMPipeline(snapshot_download(model), "CPU")

    def complete(self, system: str, user: str, schema: type[T]) -> tuple[T, Usage]:
        history = self._genai.ChatHistory()
        history.append({"role": "system", "content": f"{system}\nReply with one JSON object and nothing else."})
        history.append({"role": "user", "content": user})
        config = self._genai.GenerationConfig()
        config.max_new_tokens = self.max_new_tokens
        config.do_sample = False
        # Passed as a grammar because a plain schema allows endless blanks between fields,
        # and this model sometimes wrote nothing else.
        grammar = str(self._xgrammar.Grammar.from_json_schema(schema, any_whitespace=False))
        grammar = re.sub(r"\{(\d+), -1\}", r"{\1,}", grammar)  # "no upper limit", as OpenVINO writes it
        config.structured_output_config = self._genai.StructuredOutputConfig(grammar=grammar)
        result = self._pipeline.generate(history, config)
        metrics = result.perf_metrics
        usage = Usage(
            calls=1, input_tokens=metrics.get_num_input_tokens(), output_tokens=metrics.get_num_generated_tokens()
        )
        return parse_json(result.texts[0], schema), usage


def parse_json(text: str, schema: type[T]) -> T:
    """Read the first JSON object in ``text``, ignoring code fences and chatter."""
    start = text.find("{")
    if start == -1:
        raise LLMError(f"No JSON in model output: {text[:200]!r}")
    try:
        data, _ = json.JSONDecoder().raw_decode(text[start:])
        return schema.model_validate(data)
    except (json.JSONDecodeError, ValidationError) as error:
        raise LLMError(f"Unreadable model output: {text[:200]!r}") from error


def build_llm(settings: Settings) -> LLM:
    if settings.provider == "anthropic":
        return AnthropicLLM(settings.model, settings.effort)
    if settings.provider == "local":
        return LocalLLM(settings.local_model)
    if settings.provider == "openvino":
        return OpenVinoLLM(settings.openvino_model)
    raise ValueError(f"Unknown provider {settings.provider!r}. Use 'anthropic', 'local' or 'openvino'.")
