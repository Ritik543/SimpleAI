"""
===============================================================================
Video 11: Respond Word by Word Like ChatGPT — LLM Streaming in Python
===============================================================================

Key Points:
- Pass stream=True to client.chat.completions.create() to reduce wait time.
- Read delta = chunk.choices[0].delta.content as chunks arrive.
- Print tokens live with end="", flush=True and collect full_response for history.

Overview:
    Eliminates waiting for the full response by enabling stream=True so tokens
    appear in the terminal live as the model generates them.

What You Learn in This Video:
    1. Enabling Streaming (stream=True):
       - Instead of returning one complete response object, the API returns an
         iterator of small chunks as tokens are generated.
    2. Reading Text Deltas:
       - Each chunk carries chunk.choices[0].delta.content (a small piece of text).
       - Print each piece immediately with print(delta, end="", flush=True).
    3. Saving Streamed Output to History:
       - Accumulate every delta into full_response and append it to messages once
         the stream finishes so conversation memory still works.
===============================================================================
"""

from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()  # by default looks for .env file

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY"),
)

messages = [
    {"role": "system", "content": "You are a concise AI assistant."}
]

while True:
    user_input = input("\nMIK: ")

    if user_input.lower() in ["exit", "quit", "bye", "goodbye"]:
        break

    messages.append({"role": "user", "content": user_input})

    # Enable stream=True to receive tokens word-by-word
    stream = client.chat.completions.create(
        model=os.getenv("MODEL"),
        messages=messages,
        stream=True,
    )

    print("AI: ", end="", flush=True)
    full_response = ""

    # Read each chunk as it arrives from the model
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            print(delta, end="", flush=True)  # print immediately without newline
            full_response += delta

    print()  # newline after streaming finishes
    messages.append({"role": "assistant", "content": full_response})
