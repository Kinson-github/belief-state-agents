"""Thin wrapper around LLM APIs with token tracking.

Supports OpenAI-compatible and Anthropic APIs.  All agents call
`llm_client.generate()` so token accounting is centralized.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _load_dotenv():
    """Load .env file from project root."""
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.partition("=")
                os.environ.setdefault(key.strip(), value.strip())


_load_dotenv()


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int


class LLMClient:
    """Unified LLM interface with token budget enforcement."""

    def __init__(
        self,
        provider: str = "openai",       # "openai" | "anthropic"
        model: str = "gpt-4o",
        api_key: str | None = None,
        max_input_tokens: int | None = None,   # per-call soft cap
        max_output_tokens: int = 1024,
        temperature: float = 0.0,
    ):
        self.provider = provider
        self.model = model
        self.max_input_tokens = max_input_tokens
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature

        if provider == "openai":
            from openai import OpenAI
            self._client = OpenAI(api_key=api_key)
        elif provider == "anthropic":
            import anthropic
            self._client = anthropic.Anthropic(api_key=api_key)
        else:
            raise ValueError(f"Unknown provider: {provider}")

    def generate(
        self,
        messages: list[dict[str, str]],
        max_output_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        """Send messages and return response with token counts."""
        max_out = max_output_tokens or self.max_output_tokens
        temp = temperature if temperature is not None else self.temperature

        if self.provider == "openai":
            return self._generate_openai(messages, max_out, temp)
        else:
            return self._generate_anthropic(messages, max_out, temp)

    # ------------------------------------------------------------------
    # Provider implementations
    # ------------------------------------------------------------------
    def _generate_openai(
        self, messages: list[dict], max_out: int, temp: float
    ) -> LLMResponse:
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_completion_tokens=max_out,
            temperature=temp,
        )
        choice = resp.choices[0]
        return LLMResponse(
            text=choice.message.content or "",
            input_tokens=resp.usage.prompt_tokens,
            output_tokens=resp.usage.completion_tokens,
        )

    def _generate_anthropic(
        self, messages: list[dict], max_out: int, temp: float
    ) -> LLMResponse:
        # Separate system message if present
        system = ""
        chat_messages = []
        for m in messages:
            if m["role"] == "system":
                system = m["content"]
            else:
                chat_messages.append(m)

        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_out,
            "messages": chat_messages,
        }
        if system:
            kwargs["system"] = system
        if temp > 0:
            kwargs["temperature"] = temp

        resp = self._client.messages.create(**kwargs)
        return LLMResponse(
            text=resp.content[0].text,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
        )
