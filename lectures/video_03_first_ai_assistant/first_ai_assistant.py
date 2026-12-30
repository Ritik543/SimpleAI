"""Video 03: First AI Assistant in Python (OpenAI Standard API Style).

Mirrors Video 3:
- Uses the OpenAI-compatible SDK against local Ollama (http://127.0.0.1:11434/v1).
- Sends a single user message and reads response.choices[0].message.content.
"""

from openai import OpenAI


def create_client(
    base_url: str = "http://127.0.0.1:11434/v1",
    api_key: str = "dummy_key",
) -> OpenAI:
    return OpenAI(base_url=base_url, api_key=api_key)


def ask_once(client, prompt: str, model: str = "qwen3:4b-instruct") -> str:
    """Send a single stateless message using the OpenAI Chat Completions format."""
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content


if __name__ == "__main__":
    client = create_client()
    print("LLM Response:")
    print(ask_once(client, "Hello LLM!"))
