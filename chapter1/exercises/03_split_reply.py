"""Exercise 3: Separate the reasoning from the answer.

response.content is a list of typed blocks. This helper walks the whole
list and sorts text and thinking into two strings.

Compare with `_parse_response` in
nanobot/nanobot/providers/anthropic_provider.py, which has the same shape
and routes tool_use blocks onto a third field.
"""

import os

import anthropic
import dotenv

dotenv.load_dotenv()
client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))


def split_reply(response) -> tuple[str, str]:
    """Return (text, thinking), each joined across all blocks."""
    text = "".join(b.text for b in response.content if b.type == "text")
    thinking = "".join(b.thinking for b in response.content if b.type == "thinking")
    return text, thinking


def call(prompt: str, **extra) -> object:
    return client.messages.create(
        model="claude-opus-5-6",
        max_tokens=16000,
        messages=[{"role": "user", "content": prompt}],
        **extra,
    )


if __name__ == "__main__":
    text, thinking = split_reply(call("Say hello in five words."))
    print("plain reply:", repr(text), "| thinking:", repr(thinking))

    text, thinking = split_reply(call(
        "How many positive integers below 1000 are divisible by 7 but contain no digit 7?",
        thinking={"type": "adaptive", "display": "summarized"},
        output_config={"effort": "high"},
    ))
    print("\nhard question:", text)
    print("\nreasoning summary:", thinking)
