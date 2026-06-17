from __future__ import annotations

import asyncio
import json
import os
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class JudgeResponse:
    decision: str
    raw_text: str
    model: str
    prompt: str | None = None
    prompt_version: str | None = None
    prompt_hash: str | None = None
    cached: bool = False


class LLMClient(ABC):
    @abstractmethod
    def complete(self, prompt: str, temperature: float = 0.0, n: int = 1) -> list[str]:
        pass


class AsyncLLMClient(ABC):
    @abstractmethod
    async def complete(self, prompt: str, temperature: float = 0.0, n: int = 1) -> list[str]:
        pass


def _require_env(name: str, alt_names: list[str] | None = None) -> str:
    names = [name, *(alt_names or [])]
    for key in names:
        value = os.environ.get(key)
        if value:
            return value
    raise EnvironmentError(
        f"Missing API key. Set one of {names} in .env or the environment."
    )


class GoogleClient(LLMClient):
    def __init__(self, model: str):
        from google import genai
        from google.genai import types

        self.model = model
        self._types = types
        api_key = _require_env("GOOGLE_API_KEY", ["GEMINI_API_KEY"])
        self.client = genai.Client(api_key=api_key)

    def _generate_once(self, prompt: str, temperature: float) -> str:
        from google.genai import errors

        config = self._types.GenerateContentConfig(temperature=temperature)
        last_error: Exception | None = None
        for attempt in range(5):
            try:
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=config,
                )
                return response.text or ""
            except errors.ClientError as exc:
                last_error = exc
                if "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc):
                    time.sleep(2 ** attempt)
                    continue
                raise
        raise RuntimeError(f"Gemini rate limit exceeded for {self.model}") from last_error

    def complete(self, prompt: str, temperature: float = 0.0, n: int = 1) -> list[str]:
        return [self._generate_once(prompt, temperature) for _ in range(n)]


class AsyncGoogleClient(AsyncLLMClient):
    def __init__(self, model: str):
        self._sync = GoogleClient(model)
        self.model = model

    async def complete(self, prompt: str, temperature: float = 0.0, n: int = 1) -> list[str]:
        return await asyncio.to_thread(self._sync.complete, prompt, temperature, n)


class OpenAIClient(LLMClient):
    def __init__(self, model: str, base_url: str | None = None):
        from openai import OpenAI

        self.model = model
        kwargs = {}
        if base_url:
            kwargs["base_url"] = base_url
        api_key = _require_env("OPENAI_API_KEY")
        self.client = OpenAI(api_key=api_key, **kwargs)

    def complete(self, prompt: str, temperature: float = 0.0, n: int = 1) -> list[str]:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            n=n,
        )
        return [choice.message.content or "" for choice in response.choices]


class AsyncOpenAIClient(AsyncLLMClient):
    def __init__(self, model: str, base_url: str | None = None):
        from openai import AsyncOpenAI

        self.model = model
        kwargs = {}
        if base_url:
            kwargs["base_url"] = base_url
        api_key = _require_env("OPENAI_API_KEY")
        self.client = AsyncOpenAI(api_key=api_key, **kwargs)

    async def complete(self, prompt: str, temperature: float = 0.0, n: int = 1) -> list[str]:
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            n=n,
        )
        return [choice.message.content or "" for choice in response.choices]


class AnthropicClient(LLMClient):
    def __init__(self, model: str):
        import anthropic

        self.model = model
        self.client = anthropic.Anthropic(api_key=_require_env("ANTHROPIC_API_KEY"))

    def complete(self, prompt: str, temperature: float = 0.0, n: int = 1) -> list[str]:
        outputs: list[str] = []
        for _ in range(n):
            message = self.client.messages.create(
                model=self.model,
                max_tokens=1024,
                temperature=temperature,
                messages=[{"role": "user", "content": prompt}],
            )
            text = "".join(block.text for block in message.content if block.type == "text")
            outputs.append(text)
        return outputs


class AsyncAnthropicClient(AsyncLLMClient):
    def __init__(self, model: str):
        import anthropic

        self.model = model
        self.client = anthropic.AsyncAnthropic(api_key=_require_env("ANTHROPIC_API_KEY"))

    async def complete(self, prompt: str, temperature: float = 0.0, n: int = 1) -> list[str]:
        outputs: list[str] = []
        for _ in range(n):
            message = await self.client.messages.create(
                model=self.model,
                max_tokens=1024,
                temperature=temperature,
                messages=[{"role": "user", "content": prompt}],
            )
            text = "".join(block.text for block in message.content if block.type == "text")
            outputs.append(text)
        return outputs


def build_client(provider: str, model: str, base_url_env: str | None = None) -> LLMClient:
    if provider == "google":
        return GoogleClient(model=model)
    if provider == "openai":
        return OpenAIClient(model=model)
    if provider == "anthropic":
        return AnthropicClient(model=model)
    if provider == "openai_compatible":
        base_url = os.environ.get(base_url_env or "VLLM_BASE_URL", "http://localhost:8000/v1")
        return OpenAIClient(model=model, base_url=base_url)
    raise ValueError(f"Unknown provider: {provider}")


def build_async_client(provider: str, model: str, base_url_env: str | None = None) -> AsyncLLMClient:
    if provider == "google":
        return AsyncGoogleClient(model=model)
    if provider == "openai":
        return AsyncOpenAIClient(model=model)
    if provider == "anthropic":
        return AsyncAnthropicClient(model=model)
    if provider == "openai_compatible":
        base_url = os.environ.get(base_url_env or "VLLM_BASE_URL", "http://localhost:8000/v1")
        return AsyncOpenAIClient(model=model, base_url=base_url)
    raise ValueError(f"Unknown provider: {provider}")


def parse_decision(text: str) -> str:
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if fenced:
        text = fenced.group(1)
    try:
        payload = json.loads(text)
        if isinstance(payload, dict) and "decision" in payload:
            return normalize_decision(str(payload["decision"]))
    except json.JSONDecodeError:
        pass

    patterns = [
        r"\[\[([AB])\s*>\s*([AB])\]\]",
        r"\b([AB])\s*>\s*([AB])\b",
        r"\b([AB])\s*=\s*([AB])\b",
        r"winner[:\s]+([AB])\b",
        r"verdict[:\s]+([AB])\b",
    ]
    upper = text.upper()
    for pattern in patterns:
        match = re.search(pattern, upper)
        if match:
            left, right = match.group(1), match.group(2)
            if left == right:
                return "A=B"
            return f"{left}>{right}"

    if "TIE" in upper or "EQUAL" in upper:
        return "A=B"
    return "A=B"


def normalize_decision(decision: str) -> str:
    decision = decision.strip().upper().replace(" ", "")
    mapping = {
        "A>B": "A>B",
        "B>A": "B>A",
        "A=B": "A=B",
        "B=A": "A=B",
        "A==B": "A=B",
    }
    if decision in mapping:
        return mapping[decision]
    if ">" in decision:
        parts = decision.split(">")
        if len(parts) == 2:
            return f"{parts[0]}>{parts[1]}"
    if "=" in decision:
        return "A=B"
    raise ValueError(f"Unrecognized decision: {decision}")
