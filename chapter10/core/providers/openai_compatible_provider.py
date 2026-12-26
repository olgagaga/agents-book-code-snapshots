import json
from typing import Callable

from openai import OpenAI

from providers.base import Provider, Reply, ToolCall
from tools.base import Tool

_OPENAI_STOP = {
    "stop": "end_turn",
    "length": "max_tokens",
    "tool_calls": "tool_use",
    "content_filter": "refusal",
}


class OpenAIProvider(Provider):
    def __init__(
        self,
        model: str = "gpt-5.6-terra",
        max_tokens: int = 16000,
        api_key: str | None = None,
        base_url: str | None = None,
        reasoning_effort: str | None = None,
    ):
        self.model = model
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self._extra_content: dict[str, dict] = {}

    def _to_openai_messages(self, messages: list[dict]) -> list[dict]:
        out: list[dict] = []
        for m in messages:
            if m["role"] == "assistant" and m.get("tool_calls"):
                tool_calls: list[dict] = []
                for tc in m["tool_calls"]:
                    entry: dict = {
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": json.dumps(tc["args"]),
                        },
                    }
                    if tc["id"] in self._extra_content:
                        entry["extra_content"] = self._extra_content[tc["id"]]
                    tool_calls.append(entry)
                out.append({
                    "role": "assistant",
                    "content": m["content"] or None,
                    "tool_calls": tool_calls,
                })
            elif m["role"] == "tool":
                out.append({
                    "role": "tool",
                    "tool_call_id": m["tool_call_id"],
                    "content": m["content"],
                })
            else:
                out.append({"role": m["role"], "content": m["content"]})
        return out

    @staticmethod
    def _to_openai_tools(tools: list[Tool]) -> list[dict]:
        return [{
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.schema,
            },
        } for t in tools]

    def call(
        self,
        messages: list[dict],
        system: str = "",
        tools: list[Tool] = (),
        on_text_delta: Callable[[str], None] | None = None,
    ) -> Reply:
        oai_messages: list[dict] = []
        if system:
            oai_messages.append({"role": "system", "content": system})
        oai_messages.extend(self._to_openai_messages(messages))

        kwargs: dict = {
            "model": self.model,
            "max_completion_tokens": self.max_tokens,
            "messages": oai_messages,
            "stream": True,
        }
        if tools:
            kwargs["tools"] = self._to_openai_tools(list(tools))
        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort

        text_parts: list[str] = []
        partial: dict[int, dict] = {}
        finish_reason_raw: str | None = None

        for chunk in self.client.chat.completions.create(**kwargs):
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            if choice.finish_reason:
                finish_reason_raw = choice.finish_reason
            delta = choice.delta
            if delta.content:
                text_parts.append(delta.content)
                if on_text_delta:
                    on_text_delta(delta.content)
            for tc_delta in (delta.tool_calls or []):
                slot = partial.setdefault(tc_delta.index, {"id": "", "name": "", "args": ""})
                if tc_delta.id:
                    slot["id"] = tc_delta.id
                extra = getattr(tc_delta, "extra_content", None)
                if extra:
                    slot["extra"] = extra
                fn = tc_delta.function
                if fn and fn.name:
                    slot["name"] = fn.name
                if fn and fn.arguments:
                    slot["args"] += fn.arguments

        for p in partial.values():
            if p.get("extra"):
                self._extra_content[p["id"]] = p["extra"]

        tool_calls = [
            ToolCall(id=p["id"], name=p["name"], args=json.loads(p["args"] or "{}"))
            for p in partial.values()
        ]
        stop_reason = _OPENAI_STOP.get(finish_reason_raw or "", finish_reason_raw or "end_turn")
        if tool_calls and stop_reason == "end_turn":
            stop_reason = "tool_use"

        return Reply(text="".join(text_parts), tool_calls=tool_calls, stop_reason=stop_reason)
