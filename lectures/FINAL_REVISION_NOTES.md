# My SimpleAI Notebook — Videos 01 to 12

> Written like notebook notes while watching the playlist. Read top → bottom to revise everything in one go.

---

## Overall Flow (the whole story on 1 line)

`Setup Ollama` → `1 API call` → `.env + while loop` → `memory (messages[])` → `system prompt` → `tool calling` → `tool with params` → `agent loop (chained tools)` → `debug logs + MAX_STEPS` → `streaming` → `streaming agent + Ctrl+C`

Every video just fixes **one problem** from the video before it:

| # | Video | File | What I added |
| --- | --- | --- | --- |
| 01 | Roadmap | [roadmap.py](video_01_ai_playlist_roadmap/roadmap.py) | Big picture |
| 02 | Ollama + CAS | [ollama_cas_demo.py](video_02_local_llm_cas_storage/ollama_cas_demo.py) | Free local LLM |
| 03 | First AI call | [first_ai_assistant.py](video_03_first_ai_assistant/first_ai_assistant.py) | Python talks to LLM |
| 04 | `.env` + Loop | [conversation_loop.py](video_04_env_and_conversation_loop/conversation_loop.py) | Keep chatting, hide config |
| 05 | History | [conversation_history.py](video_05_conversation_history/conversation_history.py) | AI stops forgetting |
| 06 | System Prompt | [system_prompt.py](video_06_system_prompt/system_prompt.py) | AI gets personality/rules |
| 07 | Tools (basic) | [tool_calling_basics.py](video_07_tool_calling_basics/tool_calling_basics.py) | AI runs Python functions |
| 08 | Tools (params) | [tool_calling_params.py](video_08_tool_calling_with_params/tool_calling_params.py) | AI passes args like `city` |
| 09 | Chained Tools | [chained_tool_calling.py](video_09_chained_tool_calling/chained_tool_calling.py) | `while True` agent loop |
| 10 | Debug + Polish | [debug_logging_agent.py](video_10_debug_logging_and_polish/debug_logging_agent.py) | Logs, colors, `MAX_STEPS` |
| 11 | Streaming | [streaming_basics.py](video_11_streaming_responses/streaming_basics.py) | Word-by-word reply |
| 12 | Stream + Tools | [streaming_agent.py](video_12_streaming_agent_ctrl_c/streaming_agent.py) | Live text + tools + `Ctrl+C` |

---

## Key Definitions (Plain English — Read First!)

| Term | What it means (simple words) | Example / Why it matters |
| --- | --- | --- |
| **LLM (Large Language Model)** | An AI model trained on lots of text that predicts the next token (word piece) to answer you. | `qwen3:4b-instruct` running locally on my PC. |
| **Token** | A small chunk of text (~3–4 characters or part of a word) that an LLM reads and writes. | `"hello world"` ≈ 2 tokens. Context limits are counted in tokens. |
| **Ollama** | A free tool that downloads and runs LLMs directly on my laptop (no cloud, no API bill). | Runs a local server at `http://127.0.0.1:11434/v1`. |
| **OpenAI-Compatible API** | A standard request/response format (`client.chat.completions.create`) supported by OpenAI, Ollama, and many others. | Same Python code works locally or with cloud APIs by just changing `BASE_URL`. |
| **CAS (Content-Addressable Storage)** | Saving files by the hash (fingerprint) of their contents instead of by filename. | Ollama avoids storing duplicate model layers twice. |
| **`.env` File** | A hidden text file that stores settings/secrets (`BASE_URL`, `API_KEY`, `MODEL`) outside code. | Loaded with `load_dotenv()`. Never push `.env` to GitHub! |
| **Stateless** | The server/LLM does **not** remember previous requests automatically. | Every API call starts from zero unless I send old messages again. |
| **Conversation History (`messages[]`)** | A Python list holding the whole chat (`system`, `user`, `assistant`, `tool`) so the LLM has memory. | Sending this list every turn is what makes the AI "remember." |
| **Context Window** | The max number of tokens an LLM can see in **one** request (history + new prompt + reply). | If a chat gets too long, old messages fall outside the window or fail. |
| **Role (`system` / `user` / `assistant` / `tool`)** | Label telling the LLM *who* wrote each message in `messages[]`. | `system` = rules, `user` = me, `assistant` = AI, `tool` = Python output. |
| **System Prompt** | Special instruction placed at index `[0]` with `role="system"` that shapes AI behavior and tone. | `"Reply clearly in 2-3 sentences."` |
| **Tool / Function Calling** | Giving the LLM a list of Python functions it can *request* to run when it needs real/live data. | LLM asks for `get_weather(city="Delhi")`; Python runs it and sends the result back. |
| **Tool Schema (`TOOLS`)** | JSON description of each tool (`name`, `description`, `parameters`) sent to the LLM. | Tells the LLM *what* a tool does and *what* arguments it needs. |
| **Chained Tool Calling** | Calling multiple tools in sequence where Step 2 uses the output of Step 1. | `get_current_location()` → `"Delhi"` → `get_weather("Delhi")`. |
| **Parallel Tool Calling** | Asking for 2+ independent tools in the **same** LLM response. | `get_current_time()` + `get_weather("Delhi")` together. |
| **AI Agent / Agent Loop** | A loop (`while True` / `for step in range(MAX_STEPS)`) where the LLM keeps calling tools and thinking until it finishes. | Turns a chatbot into something that can do multi-step tasks. |
| **MAX_STEPS** | A hard cap on how many tool-calling rounds the agent can take for one user question. | Prevents infinite loops if the model keeps calling tools forever. |
| **ANSI Escape Codes** | Special text codes (like `\033[92m`) that tell the terminal to color text. | Green for AI replies, gray for debug logs, red for errors. |
| **Streaming (`stream=True`)** | Sending the AI's reply **piece by piece (live)** as each token is generated, instead of waiting for the entire answer to finish first. | Makes the app feel instant like ChatGPT — even if total generation time is the same! |
| **Chunk & Delta** | In streaming, the API returns many small objects (**chunks**). Each chunk's **`delta`** holds only the *new* tiny piece of text or tool call added since the last chunk. | Chunk 1 `delta="Hel"`, Chunk 2 `delta="lo"` → printed live as `Hello`. |
| **`flush=True`** | Tells Python's `print()` to push text to the screen **immediately** instead of waiting for a newline. | Without it, streaming looks stuck until the end. |
| **`KeyboardInterrupt` (`Ctrl+C`)** | The signal Python raises when the user presses `Ctrl+C` to stop what's running. | Catching it with `try/except` exits or cancels cleanly without an ugly crash. |

---

## V01 — Roadmap
- Path: `Basic Assistant` → `Prompt Eng` → `Tool Calling` → `RAG` → `AI Agents` → `MCP` → `Memory` → `Multi-Agent` → `LangChain/LangGraph` → `Production`
- **Why no frameworks yet?** Learn raw API + loops first. Frameworks are just wrappers over this same code.
- **Habit:** `Run → see error → read each line → understand why`.

---

## V02 — Ollama + CAS Storage
- Ollama lets me run LLMs **offline, free, private** (e.g. `qwen3:4b-instruct`).
- It starts a local server at:
  - `http://127.0.0.1:11434/v1` → OpenAI-compatible! (So later switching to OpenAI/Gemini is just changing `BASE_URL` + `API_KEY` + `MODEL`.)
  - `http://127.0.0.1:11434/api/tags` → shows which models I downloaded.
- **CAS (Content-Addressable Storage):** model files are saved by SHA-256 hash. If 2 models share a layer, Ollama keeps **1 copy** on disk (no wasting space).

---

## V03 — My First AI Assistant
```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:11434/v1", api_key="ollama")

response = client.chat.completions.create(
    model="qwen3:4b-instruct",
    messages=[{"role": "user", "content": input("MIK: ")}],
)
print("AI:", response.choices[0].message.content)
```
- `api_key="ollama"` → SDK requires *something*, Ollama ignores it locally.
- Where is the reply? **`response.choices[0].message.content`** (memorize this!).
- **Problem:** Runs once and quits. No loop, no memory.

---

## V04 — `.env` + Conversation Loop
- Stop hardcoding URL/key/model in Python → put in `.env` and call `load_dotenv()`.
  - *Gotcha in my repo:* lecture scripts read `API_KEY` & `MODEL`, while my root `.env` / `simple_ai_assistant.py` use `OLLAMA_API_KEY` & `Model`!
- Wrap everything in `while True:` with `input("\nMIK: ")`.
- Exit check: `if user_input.lower() in ["exit", "quit", "bye", "goodbye"]: break`
- 3 chat roles:
  - `user` = me
  - `assistant` = AI
  - `system` = hidden instructions
- **Problem:** Still **stateless**! If I say *"My name is Ritik"* then *"What's my name?"*, it has NO idea because I only sent the new message.

---

## V05 — Memory (Conversation History)
- **Key realization:** LLMs don't have memory. *My Python list IS the memory.*
- **Before (V04):** `messages=[{"role": "user", "content": user_input}]`
- **After (V05):**
  ```python
  messages = []  # outside loop!

  # inside loop:
  messages.append({"role": "user", "content": user_input})
  response = client.chat.completions.create(model=..., messages=messages)
  reply = response.choices[0].message.content
  messages.append({"role": "assistant", "content": reply})
  ```
- **Watch out:** Every turn sends the **entire** `messages` list again → long chats eventually hit the **context window** (token limit).

---

## V06 — System Prompt (Give AI a Personality)
- Just add `system` as the **first item** in `messages`:
  ```python
  messages = [
      {"role": "system", "content": "Be concise. Answer in 2-3 sentences."}
  ]
  ```
- Rules apply to the **whole chat** — don't have to repeat them every turn.
- Now we have the 3 basic roles: `system`, `user`, `assistant`.

---

## V07 — Tool Calling Basics
- **Why?** LLM only predicts text. It can't see my clock, files, or internet.
- **Note:** The LLM does NOT run my Python code! It only *asks* me to run it. I run it and send the result back.
- **3 things I always write:**
  1. The Python function (`get_current_time()`)
  2. `TOOLS` list (JSON schema so LLM knows the tool exists)
  3. `FUNCTION_NAME_TO_FUNCTION_MAP = {"get_current_time": get_current_time}`
- **2-call flow:**
  1. Call LLM with `tools=TOOLS` → LLM replies with `msg.tool_calls`
  2. `messages.append(msg)`  ← **don't forget this line!**
  3. Run tool → `messages.append({"role": "tool", "tool_call_id": tc.id, "content": str(result)})`
  4. Call LLM a **2nd time** → LLM reads the tool result and answers me in English.

---

## V08 — Tool Calling With Parameters
- Same as V07, just add `properties` + `required` inside the schema:
  ```python
  TOOLS = [{
      "type": "function",
      "function": {
          "name": "get_weather",
          "description": "Returns the current weather for a given city.",
          "parameters": {
              "type": "object",
              "properties": {
                  "city": {"type": "string", "description": "City name"}
              },
              "required": ["city"],
          },
      },
  }]
  ```
- Arguments come back as a **JSON string**, NOT a dict! So:
  ```python
  func_args = json.loads(tool_call.function.arguments or "{}")
  result = fn(**func_args)
  ```
  - *Why `or "{}"`?* If arguments is empty `""`, `json.loads("")` crashes. `or "{}"` saves it.
- **Problem:** A single `if msg.tool_calls:` only does **1 round** of tools. If Tool 2 needs Tool 1's output → stuck!

---

## V09 — Chained Tool Calling (The Agent Loop!)
- **The magic change:** change `if msg.tool_calls:` → **`while True:` loop**!
- Works for:
  - single tool (1 call)
  - parallel tools (2 independent tools together, e.g. time + Delhi weather)
  - chained tools (Step 1 output feeds Step 2)
  - hybrid (parallel + chained together!)

### Trace inside `messages[]` for *"What's the weather at my location?"*
```text
[0] system    → "You are a helpful AI assistant..."
[1] user      → "What's the weather at my location?"
[2] assistant → tool_calls: [get_current_location()]
[3] tool      → id=1, content="Delhi"
[4] assistant → tool_calls: [get_weather(city="Delhi")]
[5] tool      → id=2, content="30°C, Sunny"
[6] assistant → "It is 30°C and sunny in Delhi."   (no tool_calls → BREAK!)
```
That's literally all an AI agent loop is: **keep looping until `msg.tool_calls` is empty.**

---

## V10 — Debug Logging & Polish
- Print gray logs **only when `DEBUG=true`** in `.env` so normal chat stays clean:
  ```python
  def log(*args):
      if os.getenv("DEBUG", "false").lower() == "true":
          print("\033[90m[log]", *args, "\033[0m")
  ```
- Colors: `\033[90m` gray (log), `\033[92m` green (AI), `\033[91m` red (error), `\033[0m` reset.
- **Safety cap:** change `while True:` → `for step in range(MAX_STEPS):` + `else:` fallback so a dumb model can't loop forever.
- Check `choice.finish_reason == "length"` and use `msg.content or ""` (so `None` never crashes).

---

## V11 — Streaming (`stream=True`) — Deep Notebook Notes

### What IS Streaming? (Simple Definition)
- Normally (`stream=False`), the LLM generates the **entire answer in the background**, waits until the very last word is done, and only *then* sends it back in one big box.
  - → User stares at a blank screen for 5–10 seconds thinking *"is it stuck?"*
- With **streaming (`stream=True`)**, the server sends each tiny piece (**chunk**) to my terminal **the moment the model generates it** — just like ChatGPT or Claude typing word-by-word!
  ```text
  stream=False : [waiting 6 sec...] ─────────────────────► "Hello, how can I help you today?"
  stream=True  : [0.3s] "Hel" → "lo," → " how" → " can" → " I" → " help" → " you" → " today?"
  ```
- **Important mental note:** Streaming does **NOT** make total generation faster! It cuts **Time To First Token (TTFT)** — how long before the user sees the *first* word. So it *feels* 10x faster.

### How Streaming Works Under the Hood
- The API uses **SSE (Server-Sent Events)** over one open HTTP connection (stays open until `[DONE]`).
- Python receives an **iterator/generator** (`stream`) instead of a single response object.
- Each item from `for chunk in stream:` is a small **chunk** object containing a **`delta`** (meaning *"only the new tiny change since the previous chunk"*, NOT the full text so far!).
  ```text
  chunk 1 → delta.content = "Hello"   (full so far = "Hello")
  chunk 2 → delta.content = " world"  (full so far = "Hello world")
  chunk 3 → delta.content = "!"       (full so far = "Hello world!")
  chunk 4 → delta.content = None      (finish_reason = "stop" → stream done)
  ```

### The Code Pattern
```python
stream = client.chat.completions.create(model=..., messages=messages, stream=True)
full = ""
for chunk in stream:
    delta = chunk.choices[0].delta.content
    if delta:
        print(delta, end="", flush=True)
        full += delta
print()
messages.append({"role": "assistant", "content": full})
```

### Small Things People Always Forget (Margin Notes!)
- `if delta:` → the last chunk (or metadata chunks) often has `delta.content = None`. Without this check, Python prints `"None"` or crashes.
- `end=""` → stops `print()` from putting every single word on a brand-new line.
- `flush=True` → Python normally **buffers** terminal output until it sees `\n` (newline). Since we passed `end=""`, without `flush=True` nothing shows up until the whole reply finishes!
- `full += delta` → streaming only *prints* live; if I forget to collect `full` and append it to `messages[]`, the AI forgets what it just said on the next turn!
- `stream=False` vs `stream=True`:
  - `stream=False` → simple, returns `response.choices[0].message.content` in one shot. Good for backend scripts/JSON.
  - `stream=True` → better UX for chat apps, returns `chunk.choices[0].delta.content` piece by piece. Good for live UIs.

---

## V12 — Streaming Agent + `Ctrl+C`
- When `stream=True` AND `tools=TOOLS` are both ON, each chunk's `delta` looks like one of these:
  ```text
  Normal text chunk : delta.content = "Hello"
  Tool call chunk 1 : tc.index=0, tc.id="call_1", name="get_weather", arguments=""
  Tool call chunk 2 : tc.index=0, tc.id=None,     name=None,          arguments='{"ci'
  Tool call chunk 3 : tc.index=0, tc.id=None,     name=None,          arguments='ty":"Delhi"}'
  ```
- So tool calls arrive **broken in pieces** → collect them in `calls = {}` keyed by `tc.index`, gluing `name` and `arguments` together.
- Also guard `if not chunk.choices: continue` (some final chunks have empty `choices`).
- After the stream loop:
  - `if not calls:` → we already printed the answer live, save to `messages`, `break`.
  - else → run `[calls[i] for i in sorted(calls)]`, append assistant `tool_calls` + `role="tool"` results, and loop again!
- **`Ctrl+C` like Claude:**
  - `try ... except KeyboardInterrupt:` around `input()` → clean exit
  - `try ... except KeyboardInterrupt:` around agent loop → print `[Interrupted]` and go back to `MIK: `

---

## 1-Page Skeleton (Try writing this from memory!)

```python
messages = [{"role": "system", "content": "..."}]

while True:
    user_input = input("\nMIK: ")
    if user_input.lower() in ["exit", "quit", "bye", "goodbye"]:
        break
    messages.append({"role": "user", "content": user_input})

    for step in range(MAX_STEPS):
        # call LLM with messages + tools=TOOLS (+ stream=True in V12)
        # if no tool_calls -> print reply, append assistant msg, break
        # else -> append assistant msg, run each tool, append role="tool" result
```

---

## Quick Self-Check (click to reveal!)

<details>
<summary>1. Why does the AI forget my name in V04?</summary>
Because LLMs are stateless — V04 only sent the current `user_input`, not the previous `messages`.
</details>

<details>
<summary>2. What is the difference between `role="system"` and `role="user"`?</summary>
`system` sets persistent rules/personality for the whole chat; `user` is what the human asks each turn.
</details>

<details>
<summary>3. Who actually runs a tool function — the LLM or Python?</summary>
Python! The LLM only returns JSON asking for the function name and arguments.
</details>

<details>
<summary>4. What two things must be in `messages` before making the next LLM call after a tool runs?</summary>
1. The assistant's `msg` containing `tool_calls`.<br>
2. The `{"role": "tool", "tool_call_id": ..., "content": str(result)}` message.
</details>

<details>
<summary>5. Why do we write `json.loads(tc.function.arguments or "{}")`?</summary>
Arguments arrive as a JSON string, and an empty string `""` would crash `json.loads()`.
</details>

<details>
<summary>6. What single change turned V08 into an agent in V09?</summary>
Changing the one-shot `if msg.tool_calls:` into a loop (`while True:` / `for step in range(MAX_STEPS):`) that stops when `msg.tool_calls` is empty.
</details>

<details>
<summary>7. Why do we pass `flush=True` when streaming?</summary>
So Python prints each token right away instead of buffering output until a newline.
</details>

<details>
<summary>8. Why do we use `calls = {}` keyed by `tc.index` in V12?</summary>
Streamed tool call names and JSON arguments arrive split across multiple chunks, so `tc.index` lets us stitch each call back together in order.
</details>

---

## My Full Project Files
- Main app: [simple_ai_assistant.py](../simple_ai_assistant.py) + [tools.py](../tools.py) (uses real Open-Meteo weather API)
- Tool calling deep dive: [TOOL_CALLING_TUTORIAL.md](../TOOL_CALLING_TUTORIAL.md)
- Streaming tests: [Stream_test.py](../Code_snippet/Stream_test.py), [Stream_tool_test.py](../Code_snippet/Stream_tool_test.py)
