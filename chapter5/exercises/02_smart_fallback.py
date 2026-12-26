"""Exercise 2: Smarter FallbackProvider.

The chapter version catches every `Exception` and falls back. In production
it helps to separate failures that belong to one provider (rate limits, 5xx,
connection issues, a rejected API key) from failures caused by the request
itself (other 4xx errors). The next provider may well recover from the first
kind; the second kind tends to fail everywhere, so it is raised at once.

This version falls back only on the first kind and adds exponential backoff
between attempts.

Test with `ANTHROPIC_API_KEY=bogus` (falls through to the next provider) and
with `AnthropicProvider(max_tokens=-1)` (raised immediately, no fallback).
"""

import os
import time
from abc import ABC, abstractmethod
from typing import Iterator

import anthropic
import dotenv
import httpx
import openai

dotenv.load_dotenv()


class Provider(ABC):
    @abstractmethod
    def stream(self, messages: list[dict], system: str = "") -> Iterator[str]:
        ...


class AnthropicProvider(Provider):
    def __init__(self, model: str = "claude-opus-5-6", max_tokens: int = 1024):
        self.model = model
        self.max_tokens = max_tokens
        self.client = anthropic.Anthropic()

    def stream(self, messages: list[dict], system: str = "") -> Iterator[str]:
        with self.client.messages.stream(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=messages,
        ) as stream:
            for text in stream.text_stream:
                yield text


class OpenAIProvider(Provider):
    def __init__(
        self,
        model: str = "gpt-5.6-terra",
        max_tokens: int = 1024,
        api_key: str | None = None,
        base_url: str | None = None,
    ):
        self.model = model
        self.max_tokens = max_tokens
        self.client = openai.OpenAI(api_key=api_key, base_url=base_url)

    def stream(self, messages: list[dict], system: str = "") -> Iterator[str]:
        oai_messages: list[dict] = []
        if system:
            oai_messages.append({"role": "system", "content": system})
        oai_messages.extend(messages)
        stream = self.client.chat.completions.create(
            model=self.model,
            max_completion_tokens=self.max_tokens,
            messages=oai_messages,
            stream=True,
        )
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content


FALLBACK_EXCEPTIONS: tuple[type[Exception], ...] = (
    anthropic.APIConnectionError,
    openai.APIConnectionError,
    httpx.ConnectError,
    httpx.ReadTimeout,
)
FALLBACK_STATUSES = {401, 403, 429}


def _should_fall_back(error: Exception) -> bool:
    if isinstance(error, FALLBACK_EXCEPTIONS):
        return True
    status = getattr(error, "status_code", None)
    return isinstance(status, int) and (status in FALLBACK_STATUSES or status >= 500)


class SmartFallbackProvider(Provider):
    def __init__(self, providers: list[Provider], initial_backoff_s: float = 0.5):
        if not providers:
            raise ValueError("SmartFallbackProvider needs at least one provider")
        self.providers = providers
        self.initial_backoff_s = initial_backoff_s

    def stream(self, messages: list[dict], system: str = "") -> Iterator[str]:
        last_error: Exception | None = None
        backoff = self.initial_backoff_s
        for i, provider in enumerate(self.providers):
            try:
                yielded_anything = False
                for text in provider.stream(messages, system=system):
                    yielded_anything = True
                    yield text
                return
            except Exception as e:
                if yielded_anything:
                    raise
                if not _should_fall_back(e):
                    raise
                last_error = e
                if i + 1 < len(self.providers):
                    time.sleep(backoff)
                    backoff *= 2
        raise RuntimeError(f"All providers failed; last error: {last_error!r}")


if __name__ == "__main__":
    chain: list[Provider] = []
    if os.environ.get("ANTHROPIC_API_KEY"):
        chain.append(AnthropicProvider())
    if os.environ.get("OPENAI_API_KEY"):
        chain.append(OpenAIProvider(model="gpt-5.6-terra"))
    if not chain:
        raise RuntimeError("Set ANTHROPIC_API_KEY and/or OPENAI_API_KEY in .env")

    provider = SmartFallbackProvider(chain)
    messages = [{"role": "user", "content": "Who made you, in one short sentence?"}]
    for text in provider.stream(messages, system="Be concise."):
        print(text, end="", flush=True)
    print()
