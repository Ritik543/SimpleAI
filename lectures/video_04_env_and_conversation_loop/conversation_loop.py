"""
===============================================================================
Video 04: .env Configuration & Continuous Conversation Loop
===============================================================================

Key Points:
- Move BASE_URL, API_KEY, and MODEL out of code into a .env file using load_dotenv().
- Run a continuous while True chat loop with input("\\nMIK: ").
- Exit cleanly on "exit", "quit", "bye", or "goodbye".
- Still stateless: only the current user message is sent each turn.

Overview:
    Upgrades the single-shot script into an interactive terminal chat loop and
    moves secrets/settings out of Python code into a .env file.

What You Learn in This Video:
    1. Environment Variables (.env + python-dotenv):
       - load_dotenv() reads BASE_URL, API_KEY, and MODEL from a .env file so
         credentials and model names are never hardcoded in source code.
    2. Continuous Chat Loop (while True):
       - Keeps asking for input with input("\\nMIK: ") so you can chat continuously.
       - Cleanly exits when the user types "exit", "quit", "bye", or "goodbye".
    3. Chat Roles Overview:
       - user (human), assistant (AI reply), system (instructions).
    4. Statelessness (Intentional Limitation):
       - Each turn only sends the current user_input, so the AI still forgets
         earlier turns (conversation history is added next in Video 5).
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

while True:
    user_input = input("\nMIK: ")

    if user_input.lower() in ["exit", "quit", "bye", "goodbye"]:
        break

    response = client.chat.completions.create(
        model=os.getenv("MODEL"),
        messages=[
            {
                "role": "user",
                "content": user_input,
            }
        ],
    )

    print("AI:", response.choices[0].message.content)
