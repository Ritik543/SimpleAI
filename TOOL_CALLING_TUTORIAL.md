# Tool Calling Tutorial: Parallel, Chained & Hybrid Calls

A practical guide based directly on your project:
- `simple_ai_assistant.py`
- `tools.py`
- `.env` (`qwen3:1.7b` on local Ollama)

---

## 1. Quick Answer: Can Parallel and Chained Tools Run Together?

**Yes — in a hybrid flow inside the same `while True:` loop.**

Here is the exact distinction:

| Term | Meaning | Can they run at the exact same time? |
| --- | --- | --- |
| **Parallel tool calls** | Independent tools requested together in **one** LLM response (e.g., `getcurrtime()` and `getcurrlocation()`). | **Yes** — neither depends on the other. |
| **Chained (sequential) tool calls** | Step 2 needs the **output** of Step 1 (e.g., `getweathercity(city=...)` needs the `city` returned by `getcurrlocation()`). | **No** — Step 2 must wait for Step 1 to finish. |
| **Hybrid (parallel + chained)** | Step 1 runs independent tools in parallel; Step 2 uses Step 1's output to call another tool. | Step 1 runs together; Step 2 waits for Step 1. |

For your prompt `"what is the curr time and weather of mine"`, the assistant naturally does **hybrid** tool calling:
1. **LLM Call 1 (parallel):** Requests `getcurrtime()` **and** `getcurrlocation()` together.
2. **LLM Call 2 (chained):** Reads the `city` from `getcurrlocation()` and requests `getweathercity(city=...)`.
3. **LLM Call 3 (final):** Reads all tool outputs and replies in plain English.

---

## 2. Visual Diagrams

### A. Single Tool Call (2 LLM calls)
> Prompt: `"what is the current time?"`

```mermaid
sequenceDiagram
    participant U as User
    participant P as Python Loop
    participant L as LLM (qwen3:1.7b)
    participant T as Tools

    U->>P: "what is the current time?"
    P->>L: messages (system + user)
    L-->>P: tool_calls: [getcurrtime()]
    P->>T: getcurrtime()
    T-->>P: "13:54:28"
    P->>L: messages (+ assistant tool_calls + tool result)
    L-->>P: "The current time is 13:54:28." (no tool_calls)
    P-->>U: Print AI reply & break
```

### B. Parallel Tool Calls (2 LLM calls)
> Prompt: `"what is the current time and weather in Delhi?"`

Both tools are **independent** (the user already gave `"Delhi"`), so the LLM requests both at once.

```mermaid
sequenceDiagram
    participant U as User
    participant P as Python Loop
    participant L as LLM (qwen3:1.7b)
    participant T1 as getcurrtime
    participant T2 as getweathercity

    U->>P: "time and weather in Delhi?"
    P->>L: messages (system + user)
    L-->>P: tool_calls: [getcurrtime(), getweathercity("Delhi")]
    P->>T1: getcurrtime()
    P->>T2: getweathercity("Delhi")
    T1-->>P: "13:54:28"
    T2-->>P: "{city: Delhi, temp: 19.0, ...}"
    P->>L: messages (+ assistant tool_calls + both tool results)
    L-->>P: "Current time: 13:54:28. Weather in Delhi: 19°C..."
    P-->>U: Print AI reply & break
```

### C. Chained Tool Calls (3 LLM calls)
> Prompt: `"what is the weather at my location?"`

`getweathercity` **depends** on `getcurrlocation` because the city is unknown at first.

```mermaid
sequenceDiagram
    participant U as User
    participant P as Python Loop
    participant L as LLM (qwen3:1.7b)
    participant T1 as getcurrlocation
    participant T2 as getweathercity

    U->>P: "weather at my location?"
    P->>L: messages (system + user)
    L-->>P: tool_calls: [getcurrlocation()]
    P->>T1: getcurrlocation()
    T1-->>P: "{city: 'Mumbai', ...}"
    P->>L: messages (+ location result)
    L-->>P: tool_calls: [getweathercity("Mumbai")]
    P->>T2: getweathercity("Mumbai")
    T2-->>P: "{city: 'Mumbai', temp: 27.0, ...}"
    P->>L: messages (+ weather result)
    L-->>P: "Weather in Mumbai: 27°C, clear."
    P-->>U: Print AI reply & break
```

### D. Hybrid: Parallel + Chained Together (3 LLM calls)
> Prompt: `"what is the curr time and weather of mine?"`

```mermaid
flowchart LR
    U["User prompt"] --> L1["LLM Call 1"]
    L1 --> T1["getcurrtime()"]
    L1 --> T2["getcurrlocation()"]
    T1 --> L2["LLM Call 2"]
    T2 --> L2
    L2 --> T3["getweathercity(city)"]
    T3 --> L3["LLM Call 3"]
    L3 --> A["Final AI Answer"]
```

Notice:
- `getcurrtime()` and `getcurrlocation()` are **parallel** (same LLM turn).
- `getweathercity(city)` is **chained** after `getcurrlocation()` (next LLM turn).
- Total LLM calls = **3**. (Or sometimes 4 if a small model forgets to call `getcurrtime()` on Call 1 and calls it later — the `while True:` loop handles both!)

---

## 3. "LLM Parallel" vs "Python Parallel"

There are **two separate meanings** of "parallel":

### 1) LLM-level parallel (already working in your code)
In one response, the LLM puts **multiple items** in `reply.tool_calls`:
```python
reply.tool_calls == [call_1, call_2]
```
That saves an extra LLM call.

### 2) Python-level parallel (sequential right now)
In your current `simple_ai_assistant.py`:
```python
for tool_call in reply.tool_calls:
    result = fn(**function_arguments)
```
This runs `call_1` to completion, **then** runs `call_2`.
- Fine when tools are fast (`getcurrtime` takes <1 ms).
- Slower when two tools both make network calls (e.g., `getcurrlocation` takes 1s + `getweathercity` takes 1s = 2s total instead of ~1s).

### Optional: Run Independent Tools Truly Simultaneously in Python
You can use Python's built-in `ThreadPoolExecutor` (no pip install needed):

```python
from concurrent.futures import ThreadPoolExecutor
import json

def run_tool(tool_call):
    function_name = tool_call.function.name
    function_arguments = json.loads(tool_call.function.arguments or "{}")
    print(f"[tool] calling {function_name}({function_arguments})")
    fn = Function_Name_to_map[function_name]
    result = fn(**function_arguments)
    print(f"[tool] {function_name} -> {result}")
    return {
        "role": "tool",
        "tool_call_id": tool_call.id,
        "content": str(result),
    }

# Inside `while True:`, right after `message.append(reply)`:
if len(reply.tool_calls) == 1:
    message.append(run_tool(reply.tool_calls[0]))
else:
    with ThreadPoolExecutor(max_workers=len(reply.tool_calls)) as pool:
        tool_messages = list(pool.map(run_tool, reply.tool_calls))
    message.extend(tool_messages)
```

Why this is safe:
- `pool.map` preserves order and every message carries its own `tool_call_id`.
- **Every** tool call in `reply.tool_calls` finishes and is appended to `message` **before** the next LLM call.
- Chained tools still wait for the next loop iteration automatically.

> Note: On CPU-only Ollama (`qwen3:1.7b`), the **LLM thinking time** (~10–20s per call) dominates far more than tool execution time (~0.5–1s), so `ThreadPoolExecutor` mainly helps when you have multiple slow API/database calls.

---

## 4. Exact `message` History at Each Step

Seeing the exact list sent to the LLM makes tool calling click immediately.

Example for `"what is the curr time and weather of mine"`:

```python
# 0. Before loop
[
    {"role": "system", "content": "You are a concise AI assistant..."},
]

# 1. After user types prompt -> sent to LLM Call 1
[
    {"role": "system", "content": "..."},
    {"role": "user", "content": "what is the curr time and weather of mine"},
]

# 2. LLM Call 1 replies with tool_calls (appended as `reply`)
#    Python executes BOTH tools and appends tool results -> sent to LLM Call 2
[
    {"role": "system", "content": "..."},
    {"role": "user", "content": "what is the curr time and weather of mine"},
    ChatCompletionMessage(
        role="assistant",
        content="",
        tool_calls=[
            ToolCall(id="call_1", function=Function(name="getcurrtime", arguments="{}")),
            ToolCall(id="call_2", function=Function(name="getcurrlocation", arguments="{}")),
        ],
    ),
    {"role": "tool", "tool_call_id": "call_1", "content": "13:54:28"},
    {"role": "tool", "tool_call_id": "call_2", "content": "{'city': 'Delhi', ...}"},
]

# 3. LLM Call 2 replies with chained tool_call -> sent to LLM Call 3
#    ... previous messages plus:
    ChatCompletionMessage(
        role="assistant",
        content="",
        tool_calls=[
            ToolCall(id="call_3", function=Function(name="getweathercity", arguments='{"city":"Delhi"}')),
        ],
    ),
    {"role": "tool", "tool_call_id": "call_3", "content": "{'city': 'Delhi', 'temperature_c': 19.0, ...}"},

# 4. LLM Call 3 replies with final text (no tool_calls) -> print & break!
    {"role": "assistant", "content": "Time: 13:54:28. Weather in Delhi: 19°C, mainly clear."}
```

### Golden Rule of Tool Messages
Every `tool_call` in an assistant message **must** be followed by a matching `{"role": "tool", "tool_call_id": tool_call.id, "content": "..."}` message **before** calling the LLM again.

---

## 5. How Your Inner `while True:` Loop Works

Your `simple_ai_assistant.py` actually has **two** loops:

1. **Outer `while True:`** — Conversation loop (waits for `input("Ritik:\n")`).
2. **Inner `while True:`** — Agent/tool loop (keeps calling the LLM until it stops asking for tools).

```python
while True:  # Outer: one user turn
    user_input = input("Ritik:\n")
    if user_input.strip().lower() == "exit":
        break

    message.append({"role": "user", "content": user_input})

    while True:  # Inner: 1, 2, 3, ... LLM calls until final answer
        response = client.chat.completions.create(
            model=os.getenv("Model"),
            messages=message,
            temperature=0.2,
            tools=Tools,
        )
        reply = response.choices[0].message

        # Exit condition: LLM is done calling tools
        if not reply.tool_calls:
            message.append({"role": "assistant", "content": reply.content})
            print("AI:", reply.content)
            break

        # Otherwise: save assistant's tool request, run all tools, repeat loop
        message.append(reply)
        for tool_call in reply.tool_calls:
            ...
```

### Good Safety Guard: `max_steps`
A small model can occasionally loop on tools forever. Adding a step limit prevents infinite API calls:

```python
max_steps = 5
for _ in range(max_steps):
    response = client.chat.completions.create(...)
    reply = response.choices[0].message
    if not reply.tool_calls:
        message.append({"role": "assistant", "content": reply.content})
        print("AI:", reply.content)
        break
    message.append(reply)
    for tool_call in reply.tool_calls:
        ...
else:
    print("AI: Stopped after too many tool steps.")
```

---

## 6. How to Design Tools & Prompts for Reliable Chaining

1. **Clear tool descriptions:** Explain *when* to use the tool, not just what it is.
   - Good: `"Returns the current weather for a given city name. If the user doesn't provide a city, call getcurrlocation first to get the city."`
   - Weak: `"this is simple function return city weather current"`
2. **Explicit system prompt rules:** Tell the model to invoke tools directly and explain multi-step dependencies (`getcurrlocation` → `getweathercity`).
3. **Always use exact JSON Schema types:**
   - `"parameters"` (plural, not `"parameter"`)
   - `"type": "string"` (lowercase, not `"String"`)
   - Include `"required": ["city"]` for mandatory arguments.
4. **Return concise, human-readable results:** Small models read dicts like `{"temperature_c": 19.0, "condition": "Mainly clear"}` much more accurately than raw numeric codes like `weather_code: 51`.

---

## 7. Checklist of Every Bug You Already Solved in This Project

| Bug | Symptom | Fix |
| --- | --- | --- |
| `system` message appended inside `while` loop | Model got confused & repeated info | Append `system` message **once** before the loop |
| `"in 20 words"` in prompt | Model padded answers with extra details | Say `"in up to 20 words"` + `"answer only what is asked"` |
| Trailing comma in `.env` (`BASE_URL="...",`) | `python-dotenv` failed; `OpenAI` hit real OpenAI API (401 error) | Remove trailing comma; use valid `http://127.0.0.1:11434/v1` |
| `etime.now()` typo | `NameError` | Use `datetime.now()` |
| ` : else` | `SyntaxError` | Indent properly as `    else:` |
| `"get_currtime"` vs `"getcurrtime"` | `KeyError` on `Function_Name_to_map[function_name]` | Keep names identical in `Tools` and `Function_Name_to_map` |
| `"tool_call._id"` | Tool result not matched to tool call | Use `"tool_call_id": tool_call.id` |
| `reply` & `if not reply.tool_calls` outside inner `while True:` | Infinite loop calling Ollama forever | Indent everything belonging to the tool loop inside `while True:` |
| Calling `second = ...` inside `for tool_call` | Fails when 2+ tools are called together | Let the inner `while True:` call the LLM **after** all tool results are appended |
| `qwen3:4b` / `qwen3-safe:latest` on CPU-only (Intel Iris Xe) | Seemed frozen (minutes per call) | Use `qwen3:1.7b` (CPU-friendly) + print `[tool]` logs |
| `reasoning_effort="none"` on `qwen3:1.7b` | Model skipped calling tools | Keep default thinking enabled on `qwen3:1.7b` |
| `navigator.geolocation` in terminal Python | Doesn't exist outside a browser | Use IP geolocation (`urllib`) or Windows Location Services |

---

## 8. Things to Try Next (Practice Exercises)

1. **Handle unknown tool names safely:**
   ```python
   fn = Function_Name_to_map.get(function_name)
   if fn is None:
       result = f"Error: unknown tool '{function_name}'"
   else:
       result = fn(**function_arguments)
   ```
2. **Add `max_steps = 5`** to the inner loop (from Section 5).
3. **Add `ThreadPoolExecutor`** (from Section 3) and print timestamps before/after each tool call to watch parallel execution in action.
4. **Add a 4th tool** (e.g., `get_curr_date()`) and ask `"what is today's date, time, and my weather?"` — watch it call 3 tools in parallel on Call 1 and chain `getweathercity` on Call 2!
5. **Trim old `message` history** when conversations get long so CPU inference stays fast.
