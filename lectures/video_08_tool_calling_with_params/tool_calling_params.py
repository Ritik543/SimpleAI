"""
===============================================================================
Video 08: Tool Calling With Parameters — Dynamic Arguments
===============================================================================

Key Points:
- Add a parameterized tool (get_weather(city)) with required "city" in the schema.
- Parse JSON arguments from tool_call.function.arguments using json.loads().
- Call the Python function with unpacked arguments: fn(**func_args).
- Return the tool result to the model for the final response.

Overview:
    Expands tool calling so the LLM can extract arguments from the user's
    natural language (e.g. a city name) and pass them into Python functions.

What You Learn in This Video:
    1. Defining Parameters in Tool Schema:
       - Add "properties" (e.g. "city": {"type": "string"}) and "required": ["city"]
         inside the tool's parameters schema.
    2. Parsing JSON Arguments:
       - The LLM returns arguments as a JSON string in tool_call.function.arguments.
       - Use json.loads(tool_call.function.arguments or "{}") to convert it to a dict.
    3. Dynamic Function Execution:
       - Unpack the dictionary directly into the Python function: fn(**func_args).
    4. Limitation Shown:
       - Using a single "if msg.tool_calls:" only supports 1 tool round per turn.
         Chained multi-step tool calls need a loop (solved in Video 9).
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


# Tool that takes a parameter (city)
def get_weather(city):
    # Simple mock weather lookup (replace with real API if needed)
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
            "name": "get_weather",
            "description": "Returns the current weather for a given city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "City name, e.g. Delhi or London",
                    }
                },
                "required": ["city"],
            },
        },
    },
]

FUNCTION_NAME_TO_FUNCTION_MAP = {
    "get_current_time": get_current_time,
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

    response = client.chat.completions.create(
        model=os.getenv("MODEL"),
        messages=messages,
        tools=TOOLS,
    )

    msg = response.choices[0].message

    if msg.tool_calls:
        messages.append(msg)

        for tool_call in msg.tool_calls:
            func_name = tool_call.function.name
            # Parse JSON arguments string into a Python dict
            func_args = json.loads(tool_call.function.arguments or "{}")

            fn = FUNCTION_NAME_TO_FUNCTION_MAP[func_name]
            result = fn(**func_args)  # unpack arguments into the function

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": str(result),
            })

        # 2nd call to LLM API with tool results
        response = client.chat.completions.create(
            model=os.getenv("MODEL"),
            messages=messages,
        )
        msg = response.choices[0].message

    print("AI:", msg.content)
    messages.append({"role": "assistant", "content": msg.content})
