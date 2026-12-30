"""
===============================================================================
Video 03: Build Your First AI Assistant in Python
===============================================================================

Key Points:
- Connect to local Ollama using the official OpenAI Python SDK (OpenAI(base_url=..., api_key=...)).
- Send a single-turn chat completion request with role="user".
- Extract and print the model's reply from response.choices[0].message.content.

Overview:
    Writes the very first Python script that sends a prompt to a local Ollama
    model using the official OpenAI Python SDK and prints the AI's reply.

What You Learn in This Video:
    1. Creating the Client:
       - OpenAI(base_url="http://127.0.0.1:11434/v1", api_key="ollama") points
         the OpenAI SDK to your local Ollama server instead of OpenAI's cloud.
    2. Chat Completions API:
       - client.chat.completions.create(model=..., messages=[...]) sends a
         structured list of message dictionaries to the model.
    3. Message Format:
       - {"role": "user", "content": user_input} represents the human's prompt.
    4. Reading the Response:
       - The generated text lives at response.choices[0].message.content.
    5. Limitation:
       - Runs once and exits (no loop and no memory yet — fixed in Videos 4 & 5).
===============================================================================
"""

from openai import OpenAI

# Connect to local Ollama server using OpenAI-compatible client
client = OpenAI(
    base_url="http://127.0.0.1:11434/v1",
    api_key="ollama",  # required by SDK, ignored by local Ollama
)

user_input = input("MIK: ")

# Single-shot request to the LLM
response = client.chat.completions.create(
    model="qwen3:4b-instruct",
    messages=[
        {
            "role": "user",
            "content": user_input,
        }
    ],
)

print("AI:", response.choices[0].message.content)
