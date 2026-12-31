
# My SimpleAI Notebook — Videos 01 to 15

> Written like personal handwritten notebook notes while watching the playlist. Every term is explained in plain English with mini diagrams, traces, and margin notes — read top → bottom to revise everything in one go.

---

## Overall Flow (the whole story on 1 line)

`Setup Ollama` → `1 API call` → `.env + while loop` → `memory (messages[])` → `system prompt` → `tool calling` → `tool with params` → `agent loop (chained tools)` → `debug logs + MAX_STEPS` → `streaming` → `streaming agent + Ctrl+C` → `RAG Part 1 (embeddings + cosine similarity)` → `RAG Part 2 (doc search + 4 limits)` → `RAG Part 3 (chunking + vector_store.json)`

Every video just fixes **one problem** from the video before it:

| #   | Video          | File                                                                                        | What I added                   |
| --- | -------------- | ------------------------------------------------------------------------------------------- | ------------------------------ |
| 01  | Roadmap        | [roadmap.py](video_01_ai_playlist_roadmap/roadmap.py)                                       | Big picture                    |
| 02  | Ollama + CAS   | [ollama_cas_demo.py](video_02_local_llm_cas_storage/ollama_cas_demo.py)                     | Free local LLM                 |
| 03  | First AI call  | [first_ai_assistant.py](video_03_first_ai_assistant/first_ai_assistant.py)                  | Python talks to LLM            |
| 04  | `.env` + Loop  | [conversation_loop.py](video_04_env_and_conversation_loop/conversation_loop.py)             | Keep chatting, hide config     |
| 05  | History        | [conversation_history.py](video_05_conversation_history/conversation_history.py)            | AI stops forgetting            |
| 06  | System Prompt  | [system_prompt.py](video_06_system_prompt/system_prompt.py)                                 | AI gets personality/rules      |
| 07  | Tools (basic)  | [tool_calling_basics.py](video_07_tool_calling_basics/tool_calling_basics.py)               | AI runs Python functions       |
| 08  | Tools (params) | [tool_calling_params.py](video_08_tool_calling_with_params/tool_calling_params.py)          | AI passes args like `city`     |
| 09  | Chained Tools  | [chained_tool_calling.py](video_09_chained_tool_calling/chained_tool_calling.py)            | `while True` agent loop        |
| 10  | Debug + Polish | [debug_logging_agent.py](video_10_debug_logging_and_polish/debug_logging_agent.py)          | Logs, colors, `MAX_STEPS`      |
| 11  | Streaming      | [streaming_basics.py](video_11_streaming_responses/streaming_basics.py)                     | Word-by-word reply             |
| 12  | Stream + Tools | [streaming_agent.py](video_12_streaming_agent_ctrl_c/streaming_agent.py)                    | Live text + tools + `Ctrl+C`   |
| 13  | RAG Part 1     | [embeddings_cosine_demo.py](video_13_rag_part1_embeddings_cosine/embeddings_cosine_demo.py) | Embeddings + cosine similarity |
| 14  | RAG Part 2     | [doc_search.py](video_14_rag_part2_doc_search/doc_search.py)                                 | Doc search over 7 files + 4 limits |
| 15  | RAG Part 3     | [chunk_search.py](video_15_rag_part3_chunking_vector_store/chunk_search.py)                  | Chunking + `vector_store.json`     |

---

## Quick Glossary (Plain English — Read First!)

| Term                                    | What it means (simple words)                                                                             | Example / Why it matters                                               |
| --------------------------------------- | -------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------- |
| **LLM (Large Language Model)**          | An AI trained on massive text that predicts the next token (word piece) to answer you.                   | `qwen3:4b-instruct` running locally on my PC.                          |
| **Token**                               | A small chunk of text (~3–4 characters or part of a word) that an LLM reads and writes.                  | `"hello world"` ≈ 2 tokens. Limits are counted in tokens.              |
| **Ollama**                              | A free tool that downloads and runs LLMs directly on my laptop (no cloud, no API bill).                  | Local server at `http://127.0.0.1:11434/v1`.                           |
| **OpenAI-Compatible API**               | A standard request/response format (`client.chat.completions.create`) used by OpenAI, Ollama, Groq, etc. | Same Python code works locally or in the cloud by changing `BASE_URL`. |
| **CAS (Content-Addressable Storage)**   | Saving files by the SHA-256 hash (fingerprint) of their contents instead of by name.                     | Ollama avoids storing duplicate model layers twice.                    |
| **`.env` File**                         | A hidden text file storing config/secrets (`BASE_URL`, `API_KEY`, `MODEL`) outside code.                 | Loaded via `load_dotenv()`. Never commit `.env` to GitHub!             |
| **Stateless**                           | The LLM/server does **not** remember previous requests automatically.                                    | Every API call starts blank unless I resend old messages.              |
| **Conversation History (`messages[]`)** | A Python list holding the whole chat (`system`, `user`, `assistant`, `tool`) so the LLM has memory.      | Sending this list every turn is what makes the AI "remember."          |
| **Context Window**                      | Max tokens an LLM can see in **one** request (history + new prompt + reply).                             | Too many messages → old context drops off or request errors.           |
| **Role**                                | Label telling the LLM _who_ wrote each message (`system`, `user`, `assistant`, `tool`).                  | Prevents mixing up instructions, human input, and tool outputs.        |
| **System Prompt**                       | Instruction at index `[0]` with `role="system"` that sets personality, tone, and rules.                  | `"Reply clearly in 2-3 sentences."`                                    |
| **Tool / Function Calling**             | Giving the LLM a list of Python functions it can _ask_ Python to run for live/real data.                 | LLM asks for `get_weather(city="Delhi")`; Python executes it.          |
| **Tool Schema (`TOOLS`)**               | JSON description (`name`, `description`, `parameters`) sent to the LLM.                                  | Tells the LLM _what_ each tool does and _what_ arguments to send.      |
| **Chained Tool Calling**                | Calling tools in sequence where Step 2 needs Step 1's output.                                            | `get_current_location()` → `"Delhi"` → `get_weather("Delhi")`.         |
| **Parallel Tool Calling**               | LLM requests 2+ independent tools in the **same** turn.                                                  | `get_current_time()` + `get_weather("Delhi")` together.                |
| **AI Agent / Agent Loop**               | A loop (`while True` / `for step in range(MAX_STEPS)`) where the LLM keeps calling tools until done.     | Turns a chatbot into a multi-step problem solver.                      |
| **MAX_STEPS**                           | Hard cap on how many tool-calling rounds the agent can take for one prompt.                              | Stops infinite loops if the model gets stuck.                          |
| **ANSI Escape Codes**                   | Special text codes (like `\033[92m`) that tell the terminal to color text.                               | Green = AI, gray = debug logs, red = errors.                           |
| **Streaming (`stream=True`)**           | Sending tokens **piece by piece (live)** as generated instead of waiting for the full reply.             | Feels instant like ChatGPT (cuts Time To First Token).                 |
| **SSE (Server-Sent Events)**            | HTTP technique keeping one connection open so the server can push chunks until `[DONE]`.                 | Powers `stream=True` under the hood.                                   |
| **Chunk & Delta**                       | In streaming, each small object is a **chunk**; its **`delta`** holds only the _new_ tiny change.        | Chunk 1 `"Hel"`, Chunk 2 `"lo"` → printed live as `Hello`.             |
| **TTFT (Time To First Token)**          | How long the user waits before seeing the very first word appear.                                        | Streaming lowers TTFT dramatically.                                    |
| **`flush=True`**                        | Forces `print()` to show text immediately instead of buffering until a newline.                          | Without it, streaming looks frozen until the end.                      |
| **`KeyboardInterrupt` (`Ctrl+C`)**      | Signal Python raises when the user presses `Ctrl+C` to stop execution.                                   | Catch with `try/except` to exit/cancel cleanly.                        |
| **Embedding**                           | A list of numbers (vector) representing the _meaning_ of text.                                           | `"vacation"` and `"annual leave"` get very similar vectors.            |
| **Pooling**                             | Combining token-level vectors inside an embedding model into one sentence vector.                        | Gives 1 fixed-size vector (e.g. 768 dims) per document/query.          |
| **Cosine Similarity**                   | Measures the angle between two vectors (`-1` to `1`) to check semantic similarity.                       | `1.0` = same meaning, `0` = unrelated, `-1` = opposite.                |
| **Chunking**                            | Splitting a large document into smaller focused pieces before embedding.                                 | Prevents blurry embeddings and avoids blowing the LLM context window.  |
| **UTF-8 Encoding**                      | Standard rulebook mapping bytes (`0`/`1`) to characters/symbols on every OS.                             | Makes symbols like `₹` and emojis read cleanly on Windows/Mac/Linux.   |
| **Score Threshold**                     | Minimum cosine similarity required before accepting a search result.                                     | Stops irrelevant queries (e.g. `0.12`) from polluting the LLM prompt.  |
| **Chunk Overlap**                       | Repeating a small slice of Chunk `i` at the start of Chunk `i+1`.                                        | Keeps sentences/context intact across chunk boundaries.                |
| **Vector Store**                        | Storage holding chunks + their embedding vectors (JSON file or Vector DB).                               | Avoids recomputing embeddings on every restart.                        |
| **Batching**                            | Sending multiple strings in one `embeddings.create(input=[...])` call.                                   | Cuts HTTP round trips (40 chunks in batches of 10 = just 4 calls!).    |

---

## V01 — Roadmap & Why Build From Scratch

### What We're Building (Big Picture)

```text
Basic Assistant → Prompt Eng → Tool Calling → RAG → AI Agents → MCP
                → Persistent Memory → Multi-Agent → LangChain/LangGraph → Production
```

- **What is RAG?** Retrieval-Augmented Generation — searching my own PDFs/docs first and pasting the relevant parts into the prompt so the LLM answers from _my_ data.
- **What is MCP?** Model Context Protocol — a standard plug-and-play way to connect AI apps to external tools/data servers.
- **Why no frameworks yet?** Frameworks (LangChain, CrewAI, LangGraph) are just nice wrappers around the _exact_ raw API calls, `messages[]`, and `while True` loops I'm learning right here. Learn raw first → debugging later becomes easy!
- **My learning habit:** `Run → see error → read each line → understand why`.

---

## V02 — Ollama & CAS Storage (Running LLMs Locally)

### What Is Ollama?

- Normally you pay per token to call cloud APIs (OpenAI, Claude, Gemini).
- **Ollama** downloads open-weight LLMs (like `qwen3:4b-instruct`) and runs them **locally on my laptop** — free, offline, and private.
- When Ollama runs, it starts a small local web server on port `11434`:
  - `http://127.0.0.1:11434/v1` → **OpenAI-compatible endpoint**. I can use the official `openai` Python SDK with it!
  - `http://127.0.0.1:11434/api/tags` → returns a JSON list of all models I've downloaded.

### What Is CAS (Content-Addressable Storage)?

- Normal storage finds a file by its **name** (e.g. `model_v1.bin`). If you copy it, you waste disk space.
- **CAS** hashes the file's contents (SHA-256 fingerprint) and stores it under that hash (`blobs/sha256-abc123...`).
- **Why it matters:** If two models share the same base weights/layers, their SHA-256 hash matches → Ollama stores **only 1 copy** on disk!

```text
Model A manifest ──► blob sha256-aaa (weights) + blob sha256-bbb (config A)
Model B manifest ──► blob sha256-aaa (REUSED!) + blob sha256-ccc (config B)
```

- **Margin note:** `127.0.0.1` = `localhost` = my own computer. Nothing leaves my machine.

---

## V03 — My First AI Assistant in Python

### How Python Talks to the LLM

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:11434/v1", api_key="ollama")

response = client.chat.completions.create(
    model="qwen3:4b-instruct",
    messages=[{"role": "user", "content": input("MIK: ")}],
)
print("AI:", response.choices[0].message.content)
```

### Line-by-Line Mental Notes

- `OpenAI(base_url=..., api_key=...)` → creates a client object. Changing `base_url` redirects all requests from OpenAI's cloud to local Ollama.
- `api_key="ollama"` → the SDK insists on a non-empty string; Ollama ignores it locally.
- `client.chat.completions.create(...)` → sends an HTTP POST with my `model` name and `messages` list, then waits for the full answer.
- `response.choices[0].message.content` →
  - `choices` is a list (usually length 1, because you asked for 1 completion).
  - `[0]` picks the first generated reply.
  - `.message.content` is the actual text string! _(Memorize this path!)_
- **Limitation:** Runs **once** and exits. No loop, no memory.

---

## V04 — `.env` File & Continuous Conversation Loop

### What Is a `.env` File & Why Use It?

- Never hardcode URLs, model names, or secret API keys directly inside `.py` files (if you push to GitHub, everyone sees your keys!).
- Put them in a separate `.env` file (and list `.env` inside `.gitignore`!):
  ```env
  BASE_URL="http://127.0.0.1:11434/v1"
  API_KEY="ollama"
  MODEL="qwen3:4b-instruct"
  ```
- `load_dotenv()` reads `.env` and loads those values into Python's environment, so `os.getenv("MODEL")` fetches `"qwen3:4b-instruct"`.
- _Gotcha in my repo:_ lecture scripts read `API_KEY` & `MODEL`, while my root `.env` / [simple_ai_assistant.py](../simple_ai_assistant.py) use `OLLAMA_API_KEY` & `Model`!

### Continuous Loop (`while True`)

- Keeps the program running turn after turn: `user_input = input("\nMIK: ")`.
- Exit cleanly with `if user_input.lower() in ["exit", "quit", "bye", "goodbye"]: break`.
- **The 3 core chat roles:**
  - `user` = me (the human asking)
  - `assistant` = the AI model replying
  - `system` = hidden instructions shaping behavior
- **What does "stateless" mean?**
  - The LLM keeps **zero memory** between HTTP requests.
  - Turn 1: `"My name is Ritik"` → AI replies `"Hi Ritik!"`
  - Turn 2: `"What is my name?"` → AI says `"I don't know!"` because V04 only sent Turn 2!

---

## V05 — Conversation History (Memory) & Context Window

### How "Memory" Actually Works

- **Mindset shift:** LLMs do _not_ store our chat on their side. **My Python `messages[]` list IS the AI's memory.**
- **Before (V04):** `messages=[{"role": "user", "content": user_input}]` (wiped every turn!)
- **After (V05):**

  ```python
  messages = []  # defined OUTSIDE the while loop!

  # inside loop:
  messages.append({"role": "user", "content": user_input})
  response = client.chat.completions.create(model=..., messages=messages)
  reply = response.choices[0].message.content
  messages.append({"role": "assistant", "content": reply})
  ```

- Now on Turn 2, I send: `[user: "My name is Ritik", assistant: "Hi Ritik!", user: "What is my name?"]`. So the LLM _sees_ my name and answers `"Ritik"`!

### What Is the Context Window?

- The **context window** is the maximum number of **tokens** the LLM can read + write in a single API call (e.g. 8k, 32k, 128k tokens).
- Because V05 resends the _entire_ `messages[]` list on every turn:
  - Longer chat → more tokens → slower + more RAM/cost.
  - Eventually, if it overflows the context window, older messages get dropped/truncated or the API throws an error.

---

## V06 — System Prompt (Give AI a Personality & Rules)

### What Is a System Prompt?

- Just a message with `"role": "system"` placed at **index `[0]`** of `messages[]` (before the user says anything):
  ```python
  messages = [
      {
          "role": "system",
          "content": "You are a helpful and concise AI assistant. Reply clearly in 2-3 sentences."
      }
  ]
  ```
- **Why it beats repeating rules in `user` messages:**
  - Applies automatically to **every single turn** in the conversation.
  - Controls **tone** (friendly/formal), **format** (bullet points/JSON/short), **persona** (Python tutor), and **guardrails** (what _not_ to say).
  - Higher priority than ordinary user prompts (though models aren't 100% immune to prompt injection).
- **Margin note:** Always put `system` at index `[0]` so it stays cleanly separated from the `user`/`assistant` back-and-forth.

---

## V07 — Tool Calling (Function Calling) Basics

### What Is Tool Calling?

- An LLM is **only a text predictor** — by itself it cannot read my computer's clock, open files, call a weather API, or run SQL.
- **Big misconception:** The LLM does **NOT** execute my Python function! It only returns structured JSON saying _"Hey Python, please run `get_current_time()` for me and tell me what it returned."_

```text
Me ──► Python ──(prompt + TOOLS)──► LLM
                                     │
                "call get_current_time()"
                                     ▼
Me ◄── Python ◄──(final answer)── LLM ◄── Python runs get_current_time()
                                            and sends back "19:20:05"
```

### The 3 Building Blocks I Always Need

1. **Python function:** the real code (`def get_current_time(): ...`).
2. **`TOOLS` list (JSON schema):** tells the LLM the tool's `name`, `description` (crucial — LLM reads this to decide _when_ to use it!), and `parameters`.
3. **`FUNCTION_NAME_TO_FUNCTION_MAP`:** maps the string `"get_current_time"` → the actual Python function `get_current_time` so I can call it dynamically without huge `if/elif` chains.

### The 2-Call Flow (Every Detail)

1. **1st LLM call** with `tools=TOOLS` → LLM returns `msg = response.choices[0].message`.
2. If `msg.tool_calls` is present:
   - **`messages.append(msg)`** ← **MUST save the assistant's tool request first!**
   - Run the Python function → get `result`.
   - Append the result with `role="tool"` and matching `tool_call_id`:
     ```python
     messages.append({
         "role": "tool",
         "tool_call_id": tool_call.id,  # links result back to the exact request!
         "content": str(result),        # content must be a string
     })
     ```
3. **2nd LLM call** (sending updated `messages`) → LLM reads `"19:20:05"` and answers naturally: _"The current time is 7:20 PM."_

---

## V08 — Tool Calling With Parameters (Dynamic Arguments)

### Why Parameters Matter

- `get_current_time()` needs zero input.
- `get_weather(city)` needs a **city name** extracted from whatever the user typed (e.g. _"weather in Delhi?"_ → `city="Delhi"`).

### Schema Example (Copy-Paste Reference)

```python
TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Returns the current weather for a given city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "City name, e.g. Delhi or London"
                }
            },
            "required": ["city"],
        },
    },
}]
```

### Parsing Arguments Safely

- `tool_call.function.arguments` arrives as a **JSON string** (e.g. `'{"city": "Delhi"}'`), **NOT** a Python dict!
- Convert it with `json.loads()`, then unpack with `**`:
  ```python
  func_args = json.loads(tool_call.function.arguments or "{}")
  fn = FUNCTION_NAME_TO_FUNCTION_MAP[func_name]
  result = fn(**func_args)  # same as get_weather(city="Delhi")
  ```
- **Why `or "{}"`?** If a tool takes no arguments and the model sends `""` or `None`, `json.loads("")` crashes with `JSONDecodeError`. `or "{}"` safely becomes `{}`.
- **Limitation of V08:** `if msg.tool_calls:` only allows **1 round** of tools per turn. If Tool B needs Tool A's output (e.g. get location → then get weather), it gets stuck!

---

## V09 — Chained Tool Calling (The Agent Loop!)

### Single vs. Parallel vs. Chained vs. Hybrid

| Type         | Meaning                                | Example                                                                     |
| ------------ | -------------------------------------- | --------------------------------------------------------------------------- |
| **Single**   | 1 tool, then final answer              | `"What time is it?"` → `get_current_time()`                                 |
| **Parallel** | 2+ _independent_ tools in **one** step | `"Time and Delhi weather?"` → `get_current_time()` + `get_weather("Delhi")` |
| **Chained**  | Step 2 depends on Step 1's output      | `"My weather?"` → `get_current_location()` → `get_weather("Delhi")`         |
| **Hybrid**   | Parallel in Step 1 + chained in Step 2 | `"Time and my weather?"` → `[time, location]` → `[weather(city)]`           |

### The 1 Change That Turns a Script Into an AI Agent

- Replace the one-shot `if msg.tool_calls:` with a **`while True:` loop**!
- Keep looping: call LLM → if `not msg.tool_calls`, print final answer and `break`; else run all requested tools, append results, and loop again.

### Exact Trace Inside `messages[]` for _"What's the weather at my location?"_

```text
[0] system    → "You are a helpful AI assistant..."
[1] user      → "What's the weather at my location?"
[2] assistant → tool_calls: [get_current_location()]
[3] tool      → tool_call_id="call_1", content="Delhi"
[4] assistant → tool_calls: [get_weather(city="Delhi")]
[5] tool      → tool_call_id="call_2", content="30°C, Sunny"
[6] assistant → "It is 30°C and sunny in Delhi."   (no tool_calls → BREAK!)
```

That's literally all an **agent loop** is: **think → act (tool) → observe (result) → repeat until done.**

---

## V10 — Debug Logging, ANSI Colors & Safety Polish

### Toggleable Debug Logs (`DEBUG` Flag)

- When debugging an agent, I want to see which step ran and what tools returned — without cluttering normal chat output.
- Put `DEBUG="true"` in `.env` when debugging, `"false"` when demoing:
  ```python
  def log(*args):
      if os.getenv("DEBUG", "false").lower() == "true":
          print("\033[90m[log]", *args, "\033[0m")
  ```

### ANSI Escape Codes (Terminal Colors)

- Special invisible character sequences that tell the terminal to change text color:
  - `\033[90m` = gray (debug logs)
  - `\033[92m` = green (AI replies)
  - `\033[91m` = red (errors / warnings)
  - `\033[0m` = **reset** back to normal color _(always put this at the end so the whole terminal doesn't stay green!)_

### Safety Safeguards (Real-World Polish)

- **`MAX_STEPS` cap:** Replace unbounded `while True:` with `for step in range(MAX_STEPS):` + an `else:` fallback message.
  - _Why?_ If a small local model gets confused and keeps calling the same tool forever, `MAX_STEPS = 5` stops it from hanging or burning tokens.
- **`finish_reason == "length"`:** Tells you the model got cut off because it hit the max output token limit before finishing its sentence.
- **`msg.content or ""`:** Prevents crashes if `msg.content` happens to be `None` (common when the model only emits tool calls).

---

## V11 — Streaming (`stream=True`) — Deep Notebook Notes

### What IS Streaming? (Simple Definition)

- Normally (`stream=False`), the LLM generates the **entire answer in the background**, waits until the very last word is done, and only _then_ sends it back in one big box.
  - → User stares at a blank screen for 5–10 seconds thinking _"is it stuck?"_
- With **streaming (`stream=True`)**, the server sends each tiny piece (**chunk**) to my terminal **the moment the model generates it** — just like ChatGPT or Claude typing word-by-word!
  ```text
  stream=False : [waiting 6 sec...] ─────────────────────► "Hello, how can I help you today?"
  stream=True  : [0.3s] "Hel" → "lo," → " how" → " can" → " I" → " help" → " you" → " today?"
  ```
- **Important mental note:** Streaming does **NOT** make total generation faster! It cuts **Time To First Token (TTFT)** — how long before the user sees the _first_ word. So it _feels_ 10x faster.

### How Streaming Works Under the Hood

- The API uses **SSE (Server-Sent Events)** over one open HTTP connection (stays open until `[DONE]`).
- Python receives an **iterator/generator** (`stream`) instead of a single response object.
- Each item from `for chunk in stream:` is a small **chunk** object containing a **`delta`** (meaning _"only the new tiny change since the previous chunk"_, NOT the full text so far!).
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
- `full += delta` → streaming only _prints_ live; if I forget to collect `full` and append it to `messages[]`, the AI forgets what it just said on the next turn!
- `stream=False` vs `stream=True`:
  - `stream=False` → simple, returns `response.choices[0].message.content` in one shot. Good for backend scripts/JSON.
  - `stream=True` → better UX for chat apps, returns `chunk.choices[0].delta.content` piece by piece. Good for live UIs.

---

## V12 — Streaming Agent + Graceful `Ctrl+C`

### Why Streaming + Tool Calling Is Tricky

- When `stream=True` AND `tools=TOOLS` are both enabled, a single chunk's `delta` can carry **either** normal text **or** a _broken piece_ of a tool call:
  ```text
  Normal text chunk : delta.content = "Hello"
  Tool call chunk 1 : tc.index=0, tc.id="call_1", name="get_weather", arguments=""
  Tool call chunk 2 : tc.index=0, tc.id=None,     name=None,          arguments='{"ci'
  Tool call chunk 3 : tc.index=0, tc.id=None,     name=None,          arguments='ty":"Delhi"}'
  ```
- Notice how `arguments` arrives split across multiple chunks (`'{"ci'` + `'ty":"Delhi"}'`)!
- If I try to `json.loads()` on chunk 2, it crashes because the JSON is half-finished.

### How to Reassemble Streamed Tool Calls

- Keep a dict `calls = {}` keyed by **`tc.index`** (0 for the 1st tool, 1 for the 2nd parallel tool, etc.):
  - Use `calls.setdefault(tc.index, SimpleNamespace(...))` to create a bucket for each tool index.
  - As chunks arrive, keep gluing `tc.id`, `tc.function.name`, and `tc.function.arguments` into that bucket.
- **Guard empty chunks:** `if not chunk.choices: continue` (some providers send final usage/metadata chunks with empty `choices`).
- **After the stream finishes:**
  - `if not calls:` → normal text already streamed live! Save `full_text` to `messages[]` and `break`.
  - Else → sort by index `[calls[i] for i in sorted(calls)]`, append assistant message with `tool_calls`, run each tool, append `role="tool"` results, and loop!

### Graceful `Ctrl+C` Handling (`KeyboardInterrupt`)

- Pressing `Ctrl+C` sends a **`KeyboardInterrupt`** exception. Without handling it, Python dumps a scary red traceback.
- Two clean spots to wrap in `try ... except KeyboardInterrupt:`:
  1. Around `input("\nMIK: ")` → print `"Exiting..."` and `break` out of the program cleanly.
  2. Around the streaming agent loop → print `"\n[Interrupted]"` and return right back to the `MIK: ` prompt (just like canceling a reply in Claude/ChatGPT!).

---

## V13 — RAG Part 1: Embeddings & Cosine Similarity

- **Full lecture notes (transcript-verified):** [notes.md](video_13_rag_part1_embeddings_cosine/notes.md) | **Code:** [embeddings_cosine_demo.py](video_13_rag_part1_embeddings_cosine/embeddings_cosine_demo.py)
- **Why RAG?** Up to V12, my agent only knows (1) LLM training data and (2) tool outputs. For internal company docs (leave/medical/tech/RCA/hiring policies), without RAG it says *"I don't know"* or **hallucinates confidently**. Retraining is too slow/costly — RAG pastes relevant retrieved context into the prompt instead.
- **Keyword vs. Semantic Search:** Exact string matching fails on synonyms (`"leaves"` vs `"days off"` vs `"vacation"` vs `"holiday"`). Semantic search matches **meaning** using embeddings.
- **Model naming:** `nomic-embed-text:latest` = family (`nomic`) + task (`embed`) + base (`text`) + version (`latest`), **274 MB**, **768 dims**. (Chat models generate text; embedding models represent meaning for search.)
- **Embeddings & batch input:** `client.embeddings.create(model=..., input=...)` accepts either a single string or a list of strings (returning `response.data[i].embedding`, all length 768). **Pooling** combines token-level vectors into **one** final sentence vector.
- **Cosine similarity (`-1` to `1`):** Compares **angle (direction)**, ignoring length — `(1, 0)` and `(2, 0)` → `1.0`; perpendicular `(1, 0)` and `(0, 1)` → `0.0`. Formula: `np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))`.
  - Instructor demo: `"Python is a programming language"` vs `"Python is used to write AI-related code snippets"` → **`0.70`**; vs `"I love eating apples every morning"` → **`0.33`**.
- **Golden rule & limitation:** Always embed the **query** and the **knowledge base** with the **exact same embedding model**. Switching models later means regenerating **all** stored embeddings.
- **Real experiment finding (good interview point!):**
  - Query `"How many vacation days do I get?"` gave **768 dims**: HR policies scored `0.5893` (remote work — *"two **days**"*) and `0.5835` (20 days annual leave) — only `0.0058` apart — vs unrelated lunch (`0.4031`) and password reset (`0.3887`).
  - **Gotcha:** `nomic-embed-text` prefers task prefixes: `"search_query: "` for questions and `"search_document: "` for stored docs.
  - **Why `top_k` matters:** Because #1 and #2 can nearly tie, real RAG retrieves **`top_k`** chunks (e.g. 2–5), not just `top_1`, and lets the LLM pick the exact answer. (Production systems also add **reranking** or **hybrid search**.)

---

## V14 — RAG Part 2: Document Search (Without Chunking) & The 4 Big Limitations

- **Full lecture notes (transcript-verified):** [notes.md](video_14_rag_part2_doc_search/notes.md) | **Code:** [doc_search.py](video_14_rag_part2_doc_search/doc_search.py) | **KB:** [knowledge_base/](video_14_rag_part2_doc_search/knowledge_base/)
- **Pipeline:** `load_documents()` (7 `.txt` files → `{source, text}`) → `add_embeddings()` (adds `"vector"`) → `search()` (embed query, cosine similarity, sort descending with `lambda`, slice `[:top_k]`).
- **Python basics highlight:** `with open(path, "r", encoding="utf-8") as f:` auto-closes files and reads symbols like `₹` safely across all OSes.
- **Why intentionally skip chunking first?** To *prove* the **4 BIG limitations**:
  1. **1 file = 1 embedding** → blurry/inaccurate vector when a file covers many topics → **Fix: Chunking!**
  2. **Re-loading on every restart** → slow & expensive → **Fix: Save to JSON cache / Vector DB!**
  3. **Sending whole file as context** → fills context window, slows & distracts small models (`qwen3:4b`) → **Fix: Chunking!**
  4. **Irrelevant queries still return `top_k`** (e.g. `"Who is my best friend?"` → still returned `0.49`!) → **Fix: Similarity score threshold!**
- **My real run proof (whole-doc problem!):**
  - `"How many days will I get for maternity leave?"` → `leave_policy.txt` (**`0.70`**, 820 chars), `medical_policy.txt` (`0.58`), `travel_expenses.txt` (`0.54`).
  - `"Who is my best friend in my office?"` (NOT in any file!) → **still returned** `hr_docs.txt` (**`0.49`**), `leave_policy.txt` (`0.43`), `travel_expenses.txt` (`0.41`) — only a **`0.05` gap** below `0.54`!
  - **Why chunking is essential:** Whole-file embeddings are blurry (mix multiple topics), waste context sending unnecessary text, and make it hard to separate real hits from irrelevant ones with a threshold.

---

## V15 — RAG Part 3: Chunking & Local Vector Store (`vector_store.json`)

- **Full lecture notes (transcript-verified):** [notes.md](video_15_rag_part3_chunking_vector_store/notes.md) | **Code:** [chunk_search.py](video_15_rag_part3_chunking_vector_store/chunk_search.py)
- **Chunk definition:** *"A small piece of a document focused enough to match a query and complete enough to be understood on its own."* (Common size: **512–1024 tokens**; here **1 section = 1 chunk** split on `"\n\n"`.)
- **Pipeline upgrade:** `chunk_document()` (assigns `chunk_id`, strips whitespace, skips empties) → `create_chunks()` (uses **`chunks.extend(...)`**, NOT `append`!) → `add_embeddings()` → `save_vector_store()` / `load_vector_store()`.
- **Local persistence:** If `os.path.exists(VECTOR_STORE_FILE)` → load `vector_store.json` instantly (`json.load`); else build → embed → save (`json.dump(..., indent=4)`).
- **3 remaining limits:**
  1. **Stale `vector_store.json`** when `knowledge_base/` files change.
  2. **Model/dimension mismatch** (`nomic-embed-text` = **768**, `mxbai-embed-large` = **1024**) → store `embed_model` inside JSON to detect changes!
  3. **1 chunk = 1 API call** → use **batching** (e.g. 10 chunks per call; OpenAI allows up to 2,048).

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
<summary>2. What is CAS in Ollama and why is it smart?</summary>
Content-Addressable Storage saves files by SHA-256 hash, so shared model layers are stored only once on disk.
</details>

<details>
<summary>3. What is the difference between `role="system"` and `role="user"`?</summary>
`system` sets persistent rules/personality for the whole chat; `user` is what the human asks each turn.
</details>

<details>
<summary>4. Who actually runs a tool function — the LLM or Python?</summary>
Python! The LLM only returns JSON asking for the function name and arguments.
</details>

<details>
<summary>5. What two things must be in `messages` before making the next LLM call after a tool runs?</summary>
1. The assistant's `msg` containing `tool_calls`.<br>
2. The `{"role": "tool", "tool_call_id": ..., "content": str(result)}` message.
</details>

<details>
<summary>6. Why do we write `json.loads(tc.function.arguments or "{}")`?</summary>
Arguments arrive as a JSON string, and an empty string `""` would crash `json.loads()`.
</details>

<details>
<summary>7. What single change turned V08 into an agent in V09?</summary>
Changing the one-shot `if msg.tool_calls:` into a loop (`while True:` / `for step in range(MAX_STEPS):`) that stops when `msg.tool_calls` is empty.
</details>

<details>
<summary>8. Does `stream=True` make the LLM finish faster?</summary>
No — it cuts **TTFT (Time To First Token)** so the user sees text live right away instead of waiting on a blank screen.
</details>

<details>
<summary>9. Why do we pass `flush=True` when streaming?</summary>
So Python prints each token right away instead of buffering output until a newline.
</details>

<details>
<summary>10. Why do we use `calls = {}` keyed by `tc.index` in V12?</summary>
Streamed tool call names and JSON arguments arrive split across multiple chunks, so `tc.index` lets us stitch each call back together in order.
</details>

---

## My Full Project Files

- Main app: [simple_ai_assistant.py](../simple_ai_assistant.py) + [tools.py](../tools.py) (uses real Open-Meteo weather API)
- Tool calling deep dive: [TOOL_CALLING_TUTORIAL.md](../TOOL_CALLING_TUTORIAL.md)
- Streaming tests: [Stream_test.py](../Code_snippet/Stream_test.py), [Stream_tool_test.py](../Code_snippet/Stream_tool_test.py)
