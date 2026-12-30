from openai import OpenAI
import os,json 
from tools import Tools, runtool, log
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("OLLAMA_API_KEY"),
)

system_prompt = (
    "You are a concise AI assistant. Answer only what the user asks in up to 20 words. "
    "Do not repeat extra details from earlier messages. "
    "Always call tools directly instead of describing them. "
    "If the user asks multiple things, call all independent tools needed together. "
    "If the user asks for their own weather without naming a city, call getcurrlocation first, "
    "then call getweathercity with the city it returns."
)

MAX_STEPS = 5
message = [{"role": "system", "content": system_prompt}]

while True:
    user_input = input("Ritik:\n")
    if user_input.strip().lower() == "exit":
        break

    message.append({"role": "user", "content": user_input})

    for step in range(MAX_STEPS):
        response = client.chat.completions.create(
            model=os.getenv("Model"),
            messages=message,
            temperature=0.6,
            tools=Tools,
        )
        log(f"Step {step + 1} response:\n{response}")

        choice = response.choices[0]
        reply = choice.message
        if choice.finish_reason == "length" and not reply.tool_calls:
            log("[warn] Response hit max_tokens before finishing.")
            if reply.content:
                print("AI:", reply.content)
            break

        if not reply.tool_calls:
            message.append({"role": "assistant", "content": reply.content})
            print("AI:", reply.content)
            break

        log(f"Step {step + 1}: model requested {len(reply.tool_calls)} tool calls")
        message.append(reply)
        for tool_call in reply.tool_calls:
            result = runtool(tool_call)
            message.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": str(result),
                }
            )
    else:
        fallback = "Sorry, I could not finish this within the step limit."
        message.append({"role": "assistant", "content": fallback})
        print("AI:", fallback)  
        
    