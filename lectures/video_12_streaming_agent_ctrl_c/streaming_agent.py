"""
===============================================================================
Video 12: Streaming AI Agent + Graceful Ctrl+C Handling (Like Claude)
===============================================================================

Key Points:
- Combine the while True tool-calling agent loop with stream=True.
- Stream text deltas live while assembling chunked delta.tool_calls by index.
- Execute any collected tool calls and continue the loop until final text.
- Catch KeyboardInterrupt (Ctrl+C) cleanly at input and mid-stream.

Overview:
    Brings everything together: a streaming multi-step tool-calling AI agent
    that prints text live, assembles streamed tool calls, and handles Ctrl+C.

What You Learn in This Video:
    1. Streaming + Tool Calling Together:
       - When stream=True and tools=TOOLS are both active, a chunk can contain
         either delta.content (text) or delta.tool_calls (partial tool JSON).
    2. Reassembling Streamed Tool Calls:
       - Tool names and JSON arguments arrive split across chunks by tc.index.
       - A calls dict collects and concatenates id, name, and arguments per index.
    3. Agent Loop with Streaming:
       - If calls is empty -> final text already streamed; save and break.
       - If calls has tools -> execute them, append role="tool" results, and loop.
    4. Graceful Ctrl+C (KeyboardInterrupt):
       - Wraps both input() and the streaming loop so pressing Ctrl+C cancels
         cleanly instead of crashing with a Python traceback.
===============================================================================
"""

from openai import OpenAI
from dotenv import load_dotenv
from datetime import datetime
from types import SimpleNamespace
import json
import os

load_dotenv()  # by default looks for .env file

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY"),
)


def get_current_time():
    return datetime.now().strftime("%H:%M:%S")


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Returns the current local time.",
            "parameters": {"type": "object", "properties": {}},
        },
    }
]

FUNCTION_NAME_TO_FUNCTION_MAP = {
    "get_current_time": get_current_time,
}

messages = [
    {"role": "system", "content": "You are a concise AI assistant. Use tools when needed."}
]

while True:
    try:
        user_input = input("\nMIK: ")
    except KeyboardInterrupt:
        # Exit cleanly when user presses Ctrl+C at the prompt
        print("\nExiting...")
        break

    if user_input.lower() in ["exit", "quit", "bye", "goodbye"]:
        break

    messages.append({"role": "user", "content": user_input})

    try:
        # Agent loop with streaming enabled
        while True:
            stream = client.chat.completions.create(
                model=os.getenv("MODEL"),
                messages=messages,
                tools=TOOLS,
                stream=True,
            )

            full_text = ""
            calls = {}  # collect streamed tool call chunks by index

            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta

                # Stream normal text tokens live
                if delta.content:
                    if not full_text:
                        print("AI: ", end="", flush=True)
                    print(delta.content, end="", flush=True)
                    full_text += delta.content

                # Collect tool call pieces across chunks
                if delta.tool_calls:
                    for tc in delta.tool_calls:
                        obj = calls.setdefault(
                            tc.index,
                            SimpleNamespace(id="", function=SimpleNamespace(name="", arguments="")),
                        )
                        if tc.id:
                            obj.id = tc.id
                        if tc.function and tc.function.name:
                            obj.function.name += tc.function.name
                        if tc.function and tc.function.arguments:
                            obj.function.arguments += tc.function.arguments

            # If no tools were called, we are done with this turn
            if not calls:
                if full_text:
                    print()
                messages.append({"role": "assistant", "content": full_text})
                break

            # Execute collected tool calls and continue the agent loop
            tool_calls = [calls[i] for i in sorted(calls)]
            messages.append({
                "role": "assistant",
                "content": full_text or None,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in tool_calls
                ],
            })

            for tc in tool_calls:
                func_args = json.loads(tc.function.arguments or "{}")
                result = FUNCTION_NAME_TO_FUNCTION_MAP[tc.function.name](**func_args)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": str(result),
                })

    except KeyboardInterrupt:
        # Handle Ctrl+C mid-stream without crashing
        print("\n[Interrupted]")
