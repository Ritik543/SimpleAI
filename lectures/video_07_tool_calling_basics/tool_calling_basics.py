"""
===============================================================================
Video 07: Make Your AI Assistant Use Tools — Function Calling Basics
===============================================================================

Key Points:
- Define a Python tool function (get_current_time) and its JSON schema in TOOLS.
- Map tool names to functions using FUNCTION_NAME_TO_FUNCTION_MAP.
- Pass tools=TOOLS to the LLM, run the requested tool if msg.tool_calls is set.
- Send the tool output back with role="tool" and make a 2nd LLM call for the final answer.

Overview:
    Gives the LLM the ability to call real Python functions (like checking the
    current clock time) instead of guessing or saying it has no live access.

What You Learn in This Video:
    1. Why Tools Are Needed:
       - LLMs only predict text from training data; they cannot see your clock,
         files, or live APIs unless you expose tools to them.
    2. Tool Schema (TOOLS):
       - A JSON-style dictionary describing each function's name, description,
         and parameters so the LLM knows when and how to request it.
    3. Function Map (FUNCTION_NAME_TO_FUNCTION_MAP):
       - Maps the string tool name returned by the LLM to the real Python function.
    4. Two-Step Tool Flow:
       - 1st LLM call (with tools=TOOLS) -> LLM returns msg.tool_calls.
       - Python runs the tool and appends {"role": "tool", "tool_call_id": ..., "content": ...}.
       - 2nd LLM call -> LLM reads the tool result and writes the final answer.
===============================================================================
"""

from openai import OpenAI
from dotenv import load_dotenv
from datetime import datetime
import os

load_dotenv()  # by default looks for .env file

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY"),
)


# 1. Define a Python function the AI can call
def get_current_time():
    return datetime.now().strftime("%H:%M:%S")


# 2. Describe the tool for the LLM (schema)
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Returns the current local time (HH:MM:SS).",
            "parameters": {"type": "object", "properties": {}},
        },
    }
]

# 3. Map tool names to actual Python functions
FUNCTION_NAME_TO_FUNCTION_MAP = {
    "get_current_time": get_current_time,
}

messages = [
    {"role": "system", "content": "You are a helpful AI assistant. Use tools when needed."}
]

while True:
    user_input = input("\nMIK: ")

    if user_input.lower() in ["exit", "quit", "bye", "goodbye"]:
        break

    messages.append({"role": "user", "content": user_input})

    # 1st call to LLM API (with tools enabled)
    response = client.chat.completions.create(
        model=os.getenv("MODEL"),
        messages=messages,
        tools=TOOLS,
    )

    msg = response.choices[0].message

    # Check if the LLM decided to call a tool
    if msg.tool_calls:
        messages.append(msg)  # save assistant's tool call request

        for tool_call in msg.tool_calls:
            func_name = tool_call.function.name
            fn = FUNCTION_NAME_TO_FUNCTION_MAP[func_name]
            result = fn()

            # Send tool output back with role="tool"
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": str(result),
            })

        # 2nd call to LLM API so it can answer using the tool result
        response = client.chat.completions.create(
            model=os.getenv("MODEL"),
            messages=messages,
        )
        msg = response.choices[0].message

    print("AI:", msg.content)
    messages.append({"role": "assistant", "content": msg.content})
