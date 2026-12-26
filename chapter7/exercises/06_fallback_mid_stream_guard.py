"""Exercise 6 (stretch): Test the mid-stream guard in `FallbackProvider`.

The chapter's `FallbackProvider` moves on to the next provider when one fails,
unless that provider has already streamed text to the user. The second case
only happens when a connection drops halfway through an answer, so it is hard
to provoke against a real API. Three scripted fakes make every path
reproducible without a key:

  - `_FailsImmediately` raises before producing any output.
  - `_FailsMidStream` streams a few characters, then raises.
  - `_Succeeds` streams its text and returns a matching `Reply`.

`FallbackProvider` and the dataclasses are copied here so the file runs on its
own; in the agent, import them from `providers` and `tools` instead.
"""

from dataclasses import dataclass, field
from typing import Callable


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass
class Reply:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)


@dataclass
class Tool:
    name: str
    description: str
    schema: dict
    run: Callable[[dict], str]


class FallbackProvider:
    """Try each provider in order; fall back on exceptions, unless a previous
    provider has already begun streaming text — in which case re-raise so the
    user does not see two answers stitched together."""

    def __init__(self, providers: list):
        if not providers:
            raise ValueError("FallbackProvider needs at least one provider")
        self.providers = providers

    def call(
        self,
        messages: list[dict],
        system: str = "",
        tools: list[Tool] = (),
        on_text_delta: Callable[[str], None] | None = None,
    ) -> Reply:
        last_error: Exception | None = None
        for provider in self.providers:
            streamed = False

            def wrapped(text: str) -> None:
                nonlocal streamed
                streamed = True
                if on_text_delta is not None:
                    on_text_delta(text)

            try:
                return provider.call(
                    messages, system=system, tools=tools, on_text_delta=wrapped,
                )
            except Exception as exc:
                if streamed:
                    raise
                last_error = exc
                continue
        raise RuntimeError(f"All providers failed; last error: {last_error!r}")


# -- Scripted fakes for deterministic tests --------------------------------

class _FailsImmediately:
    """Raises before producing any output — auth failure, network error, etc."""

    def __init__(self, exc: Exception):
        self.exc = exc

    def call(self, messages, system="", tools=(), on_text_delta=None):
        raise self.exc


class _FailsMidStream:
    """Streams some text, then raises."""

    def __init__(self, prefix: str, exc: Exception):
        self.prefix = prefix
        self.exc = exc

    def call(self, messages, system="", tools=(), on_text_delta=None):
        if on_text_delta:
            on_text_delta(self.prefix)
        raise self.exc


class _Succeeds:
    """Streams its text through the callback and returns a matching Reply."""

    def __init__(self, text: str):
        self.text = text

    def call(self, messages, system="", tools=(), on_text_delta=None):
        for ch in self.text:
            if on_text_delta:
                on_text_delta(ch)
        return Reply(text=self.text)


if __name__ == "__main__":
    seen: list[str] = []

    fp = FallbackProvider([_FailsImmediately(RuntimeError("auth")), _Succeeds("hello")])
    reply = fp.call([], on_text_delta=seen.append)
    assert reply.text == "hello"
    assert "".join(seen) == "hello"
    print("fallback after pre-stream failure:", reply.text)

    seen.clear()
    fp = FallbackProvider([_FailsMidStream("Once upon ", RuntimeError("rate limit")),
                           _Succeeds("a happy ending")])
    try:
        fp.call([], on_text_delta=seen.append)
    except RuntimeError as exc:
        assert "rate limit" in str(exc), exc
        assert "".join(seen) == "Once upon "
        print("mid-stream failure re-raised; user saw:", repr("".join(seen)))
    else:
        raise AssertionError("mid-stream failure should have re-raised")

    seen.clear()
    fp = FallbackProvider([
        _FailsImmediately(RuntimeError("first failure")),
        _FailsImmediately(RuntimeError("second failure")),
    ])
    try:
        fp.call([], on_text_delta=seen.append)
    except RuntimeError as exc:
        assert "second failure" in str(exc), exc
        assert seen == []
        print("all providers failed, last error surfaced:", exc)
    else:
        raise AssertionError("all-fail should have raised")
