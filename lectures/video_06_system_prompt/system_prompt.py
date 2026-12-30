"""
===============================================================================
Video 06: Give Your AI Assistant a Personality — System Prompt Basics
===============================================================================

Key Points:
- Add a {"role": "system", "content": system_prompt} entry at the start of messages.
- System prompt sets the AI's personality, tone, and response rules.
- Works alongside user and assistant messages in the conversation history.

Overview:
    Introduces the third chat role ("system") to control the AI's personality,
    tone, formatting, and rules across the entire conversation.

What You Learn in This Video:
    1. The "system" Role:
       - Placed as the first item in messages: {"role": "system", "content": ...}.
       - Acts as hidden instructions that guide how the assistant behaves.
    2. Prompt Engineering Basics:
       - You can set constraints (e.g., "Reply clearly in 2-3 sentences"),
         persona, or output style without repeating them in every user prompt.
    3. Full Role Trio:
       - system (rules/persona) + user (questions) + assistant (AI replies).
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

# System prompt defines the AI's personality, tone, and rules
system_prompt = (
    "You are a helpful and concise AI assistant. "
    "Reply clearly in 2-3 sentences."
)

# Start history with the system message first
messages = [
    {"role": "system", "content": system_prompt}
]

while True:
    user_input = input("\nMIK: ")

    if user_input.lower() in ["exit", "quit", "bye", "goodbye"]:
        break

    # Add user message to history
    messages.append({"role": "user", "content": user_input})

    response = client.chat.completions.create(
        model=os.getenv("MODEL"),
        messages=messages,
    )

    reply = response.choices[0].message.content
    print("AI:", reply)

    # Save assistant reply to history
    messages.append({"role": "assistant", "content": reply})
