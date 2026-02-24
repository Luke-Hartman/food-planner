"""Hello world script demonstrating basic OpenAI API usage."""

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI()

response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Say 'Hello, world!' in exactly those words."}],
)
print(response.choices[0].message.content)
