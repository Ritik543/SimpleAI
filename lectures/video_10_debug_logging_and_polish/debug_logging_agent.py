"""
===============================================================================
Video 10: Make Your AI Agent Look Cool — Debug Logging & Safety Polish
===============================================================================

Key Points:
- Toggle gray terminal debug logs with DEBUG=true in .env.
- Add colored terminal output for AI replies and errors.
- Guard against infinite loops using MAX_STEPS.
- Handle finish_reason == "length" and empty msg.content safely.

Overview:
    Polishes the agent for real-world reliability and developer visibility by
    adding toggleable debug logs, ANSI terminal colors, and loop safeguards.

What You Learn in This Video:
    1. Toggleable Debug Logging (DEBUG=true in .env):
       - A simple log(*args) helper prints gray diagnostic messages only when
         DEBUG=true, keeping the normal chat output clean.
    2. ANSI Terminal Colors:
       - Uses escape codes (e.g. \\033[92m green, \\033[90m gray, \\033[91m red)
         so AI replies, debug logs, and errors are easy to tell apart.
    3. Infinite-Loop Protection (MAX_STEPS):
       - Replaces unbounded while True with `for step in range(MAX_STEPS):` so a
         confused model cannot loop forever.
    4. Edge-Case Handling:
       - Safely handles finish_reason == "length" and None msg.content values.
===============================================================================
"""

from openai import OpenAI
from dotenv import load_dotenv
from datetime import datetime
import json
import os

load_dotenv()  # by default looks for .env file


# Print gray debug logs only when DEBUG=true in .env
def log(*args):
    if os.getenv("DEBUG", "false").lower() == "true":
        print("\033[90m[log]", *args, "\033[0m")


client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY"),
)


def get_current_time():
    return datetime.now().strftime("%H:%M:%S")


def get_current_location():
    return "Delhi"


def get_weather(city):
    return f"28°C, Clear in {city}"


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Returns the current local time.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_location",
            "description": "Returns the user's current city.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Returns weather for a given city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    },
]

FUNCTION_NAME_TO_FUNCTION_MAP = {
    "get_current_time": get_current_time,
    "get_current_location": get_current_location,
    "get_weather": get_weather,
}

messages = [
    {"role": "system", "content": "You are a concise AI assistant."}
]

MAX_STEPS = 5  # safety limit to prevent infinite tool loops

while True:
    user_input = input("\nMIK: ")

    if user_input.lower() in ["exit", "quit", "bye", "goodbye"]:
        break

    messages.append({"role": "user", "content": user_input})

    for step in range(MAX_STEPS):
        response = client.chat.completions.create(
            model=os.getenv("MODEL"),
            messages=messages,
            tools=TOOLS,
        )

        choice = response.choices[0]
        msg = choice.message
        log(f"Step {step + 1}: finish_reason={choice.finish_reason}")

        # Handle token limit reached before finishing
        if choice.finish_reason == "length" and not msg.tool_calls:
            if msg.content:
                print("\033[92mAI:\033[0m", msg.content)
            break

        # Final text answer
        if not msg.tool_calls:
            reply = msg.content or ""
            print("\033[92mAI:\033[0m", reply)
            messages.append({"role": "assistant", "content": reply})
            break

        # Execute requested tools
        log(f"Running {len(msg.tool_calls)} tool(s)...")
        messages.append(msg)
        for tool_call in msg.tool_calls:
            func_name = tool_call.function.name
            func_args = json.loads(tool_call.function.arguments or "{}")
            result = FUNCTION_NAME_TO_FUNCTION_MAP[func_name](**func_args)
            log(f"Tool {func_name} -> {result}")

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": str(result),
            })
    else:
        print("\033[91mAI: Reached max tool steps.\033[0m")
