"""
===============================================================================
Video 09: Chained Tool Calling — Build the Autonomous Agent Loop
===============================================================================

Key Points:
- Replace the single "if msg.tool_calls:" check with a "while True:" agent loop.
- Allows multi-step / chained tool calls (e.g. get_current_location -> get_weather).
- Loop keeps executing tools and calling the LLM until msg.tool_calls is empty.

Overview:
    Transforms the assistant into a true multi-step AI agent by replacing the
    one-shot "if msg.tool_calls:" check with a continuous "while True:" loop.

What You Learn in This Video:
    1. Why Chained Tool Calling Matters:
       - If the user asks "What is the weather at my location?", the LLM must:
         Step 1: Call get_current_location() -> returns "Delhi".
         Step 2: Call get_weather(city="Delhi") -> returns "30°C, Sunny".
         Step 3: Reply to the user with the final answer.
    2. The Agent Loop (while True):
       - Every iteration calls the LLM with tools=TOOLS.
       - If msg.tool_calls is empty -> print final reply, save it, and break.
       - Otherwise -> append msg, run all requested tools, append role="tool"
         results, and loop back to call the LLM again.
    3. Parallel + Sequential Support:
       - Handles both multiple tools in one step and chained tools across steps.
===============================================================================
"""

from openai import OpenAI
from dotenv import load_dotenv
from datetime import datetime
import json
import os

load_dotenv()  # by default looks for .env file

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY"),
)


def get_current_time():
    return datetime.now().strftime("%H:%M:%S")


def get_current_location():
    return "Delhi"


def get_weather(city):
    sample_weather = {
        "delhi": "30°C, Sunny",
        "mumbai": "28°C, Humid",
        "london": "16°C, Cloudy",
    }
    return sample_weather.get(city.lower(), f"24°C, Clear in {city}")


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
            "description": "Returns weather for a city. Call get_current_location first if city is unknown.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"}
                },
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
    {"role": "system", "content": "You are a helpful AI assistant. Use tools when needed."}
]

while True:
    user_input = input("\nMIK: ")

    if user_input.lower() in ["exit", "quit", "bye", "goodbye"]:
        break

    messages.append({"role": "user", "content": user_input})

    # Agent loop: keep calling tools until the LLM returns a final text answer
    while True:
        response = client.chat.completions.create(
            model=os.getenv("MODEL"),
            messages=messages,
            tools=TOOLS,
        )

        msg = response.choices[0].message

        # No more tool calls -> we have the final answer
        if not msg.tool_calls:
            print("AI:", msg.content)
            messages.append({"role": "assistant", "content": msg.content})
            break

        # Save assistant's tool request and execute each requested tool
        messages.append(msg)

        for tool_call in msg.tool_calls:
            func_name = tool_call.function.name
            func_args = json.loads(tool_call.function.arguments or "{}")

            fn = FUNCTION_NAME_TO_FUNCTION_MAP[func_name]
            result = fn(**func_args)

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": str(result),
            })
