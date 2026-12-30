from openai import OpenAI
import os
import sys
from types import SimpleNamespace
from dotenv import load_dotenv

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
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

    calls={}

    full_response = ""
    for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        if delta.tool_calls:
            for tc in (delta.tool_calls or []):
                obj = calls.setdefault(tc.index, SimpleNamespace(id="", function=SimpleNamespace(name="", arguments="")))           
                if tc.id:
                    obj.id=tc.id

                if tc.function and tc.function.arguments:
                    obj.function.arguments += tc.function.arguments
                if tc.function and tc.function.name:
                    obj.function.name += tc.function.name
        
   
    finaltoolcall = []
    for finaltc in sorted(calls):
        finaltoolcall.append(calls[finaltc])

    print("final tool call array -->", finaltoolcall)