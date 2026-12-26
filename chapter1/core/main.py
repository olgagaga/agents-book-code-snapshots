import anthropic
import os
import dotenv

dotenv.load_dotenv()  # Load environment variables from .env file

client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

response = client.messages.create(
    model="claude-opus-5-6",
    max_tokens=16000,
    messages=[{"role": "user", "content": "Say hello in five words."}]
)

for block in response.content:
    if block.type == "text":
        print(block.text)