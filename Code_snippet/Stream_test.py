from openai import OpenAI
import os
from dotenv import load_dotenv
from tools import Tools

load_dotenv()

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("OLLAMA_API_KEY"),
)

system_prompt = "You are a concise AI assistant. "
messages = [{"role": "system", "content": system_prompt}]

while True:
    user_input = input("Ritik:\n")
    if user_input.strip().lower() == "exit":
        break

    messages.append({"role": "user", "content": user_input})

    stream = client.chat.completions.create(
        model=os.getenv("Model"),
        messages=messages,
        tools=Tools,
        stream=True,
    )

    full_response = ""
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            print(delta, end="", flush=True)
            full_response += delta
    # print()

    messages.append({"role": "assistant", "content": full_response})
    print("\nSaved messages:", messages)
