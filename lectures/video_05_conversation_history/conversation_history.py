"""
===============================================================================
Video 05: Give Your AI Assistant Memory — Conversation History & Context Window
===============================================================================

Key Points:
- LLMs are stateless by default and forget earlier turns.
- Keep a messages list in memory and append both user and assistant replies.
- Send the full messages list on every API call so the AI remembers context.

Overview:
    Fixes the stateless problem from Video 4 by storing all user and assistant
    messages in a list so the AI remembers your name and earlier context.

What You Learn in This Video:
    1. Why LLMs Forget by Default:
       - Every API call is independent (stateless). The model only knows what
         you send inside the messages=[...] list on that specific request.
    2. Maintaining Conversation History:
       - Append {"role": "user", "content": user_input} before the API call.
       - Append {"role": "assistant", "content": reply} after getting the reply.
    3. Context Window Awareness:
       - Because the entire messages list is re-sent every turn, very long
         conversations eventually hit the model's token/context limit.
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

# Store full chat history so the model remembers previous turns
messages = []

while True:
    user_input = input("\nMIK: ")

    if user_input.lower() in ["exit", "quit", "bye", "goodbye"]:
        break

    # Add user message to history
    messages.append({"role": "user", "content": user_input})

    response = client.chat.completions.create(
        model=os.getenv("MODEL"),
        messages=messages,  # send entire conversation history
    )

    reply = response.choices[0].message.content
    print("AI:", reply)

    # Save assistant reply so next turn has full context
    messages.append({"role": "assistant", "content": reply})
