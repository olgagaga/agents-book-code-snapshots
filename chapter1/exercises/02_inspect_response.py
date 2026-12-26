"""Exercise 2: Inspect the response object.

On a question that takes real work, response.content is no longer a
single text block. Print it raw to see what is actually there, and watch
the token bill: thinking tokens count toward output usage.
"""

import os

import anthropic
import dotenv

dotenv.load_dotenv()
client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

response = client.messages.create(
    model="claude-opus-5-6",
    max_tokens=16000,
    thinking={"type": "adaptive", "display": "summarized"},
    output_config={"effort": "high"},
    messages=[{"role": "user", "content": "How many positive integers below 1000 are divisible by 7 but contain no digit 7?"}],
)

print("--- response.content ---")
for i, block in enumerate(response.content):
    print(f"[{i}] type={block.type!r}")
    print(block)
    print()

print("--- response.stop_reason ---")
print(response.stop_reason)

print("\n--- response.usage ---")
print(response.usage)
