# SimpleAI — Final Revision Notes (Videos 01–12)

> **One-stop revision guide** combining all 12 lectures into a single end-to-end flow: from setting up a local LLM in Python all the way to building a streaming, multi-step, tool-calling AI agent.

---

## 1. The Big Picture Flow (How Everything Connects)

Each video solves **one limitation** from the previous video:

```mermaid
flowchart TD
    V1["V01: Roadmap\n(Big picture)"] --> V2["V02: Ollama + CAS\n(Run LLMs locally & free)"]
    V2 --> V3["V03: First API Call\n(Single-shot Python script)"]
    V3 --> V4["V04: .env + while True\n(Config + continuous chat)"]
    V4 --> V5["V05: messages[] History\n(Memory across turns)"]
    V5 --> V6["V06: system Prompt\n(Personality & rules)"]
    V6 --> V7["V07: Tool Calling Basics\n(LLM calls Python functions)"]
    V7 --> V8["V08: Tool Parameters\n(json.loads + dynamic args)"]
    V8 --> V9["V09: Agent Loop\n(while True chained tools)"]
    V9 --> V10["V10: Debug + Polish\n(DEBUG logs, colors, MAX_STEPS)"]
    V10 --> V11["V11: Streaming\n(stream=True word-by-word)"]
    V11 --> V12["V12: Streaming Agent\n(Tools + stream + Ctrl+C)"]
```

### Quick Index of All 12 Lectures

| Video | Topic | File | Problem Solved |
| --- | --- | --- | --- |
| **01** | Playlist Roadmap | [roadmap.py](video_01_ai_playlist_roadmap/roadmap.py) | Where are we going? Full AI learning path |
| **02** | Ollama & CAS Storage | [ollama_cas_demo.py](video_02_local_llm_cas_storage/ollama_cas_demo.py) | Run LLMs offline for free without duplicate weights |
| **03** | First AI Assistant | [first_ai_assistant.py](video_03_first_ai_assistant/first_ai_assistant.py) | Talk to a local LLM from Python using OpenAI SDK |
| **04** | `.env` & Chat Loop | [conversation_loop.py](video_04_env_and_conversation_loop/conversation_loop.py) | Stop hardcoding config; chat continuously |
| **05** | Conversation History | [conversation_history.py](video_05_conversation_history/conversation_history.py) | Fix stateless amnesia using `messages` list |
| **06** | System Prompt | [system_prompt.py](video_06_system_prompt/system_prompt.py) | Control AI tone, rules, and persona |
| **07** | Tool Calling Basics | [tool_calling_basics.py](video_07_tool_calling_basics/tool_calling_basics.py) | Let LLM execute real Python functions |
| **08** | Tool Parameters | [tool_calling_params.py](video_08_tool_calling_with_params/tool_calling_params.py) | Pass dynamic arguments (e.g. `city`) from user prompt |
| **09** | Chained Tool Calling | [chained_tool_calling.py](video_09_chained_tool_calling/chained_tool_calling.py) | Multi-step agent loop (`while True` until no tool calls) |
| **10** | Debug Logging & Polish | [debug_logging_agent.py](video_10_debug_logging_and_polish/debug_logging_agent.py) | Visibility (`DEBUG=true`), ANSI colors, `MAX_STEPS` safety |
| **11** | Streaming Responses | [streaming_basics.py](video_11_streaming_responses/streaming_basics.py) | Print tokens live word-by-word (`stream=True`) |
| **12** | Streaming Agent + Ctrl+C | [streaming_agent.py](video_12_streaming_agent_ctrl_c/streaming_agent.py) | Combine streaming + tool calling + graceful `KeyboardInterrupt` |

---

## 2. Step-by-Step Revision (Start to Finish)

### Video 01 — Playlist Roadmap & Core Architecture
- **Progression:** Basic AI Assistant → Prompt Engineering → Tool Calling → RAG → AI Agents → MCP → Persistent Memory → Multi-Agent Systems → Frameworks (LangChain/LangGraph) → Production.
- **Why build from scratch first:** Understanding raw API calls, `messages`, and loops makes frameworks easy to understand and debug later.
- **Core learning habit:** `Run -> Observe Error -> Understand Each Line -> Learn from Mistakes`.

---

### Video 02 — Local LLMs with Ollama & CAS Storage
- **Why Ollama:** Free, offline, private local LLMs (e.g., `qwen3:4b-instruct`).
- **OpenAI-Compatible API:** Ollama runs at `http://127.0.0.1:11434/v1`. Switching between local Ollama and cloud OpenAI later is just changing `BASE_URL`, `API_KEY`, and `MODEL`.
- **CAS (Content-Addressable Storage):** Model weights are stored as SHA-256 hashed blobs so shared base layers aren't duplicated on disk.
- **Verify setup:** `GET http://127.0.0.1:11434/api/tags` returns all installed local models.

---

### Video 03 — First AI Assistant in Python
- **Core pattern:**
  ```python
  from openai import OpenAI

  client = OpenAI(base_url="http://127.0.0.1:11434/v1", api_key="ollama")
  response = client.chat.completions.create(
      model="qwen3:4b-instruct",
      messages=[{"role": "user", "content": input("MIK: ")}],
  )
  print("AI:", response.choices[0].message.content)
  ```
- **Limitation:** Runs once and exits (no loop, no memory).

---

### Video 04 — `.env` Configuration & Continuous Loop
- **What changed:**
  1. Move `BASE_URL`, `API_KEY`, and `MODEL` into a `.env` file.
  2. Load them with `load_dotenv()` and `os.getenv(...)` (never hardcode secrets/config).
  3. Wrap the call in `while True:` with `user_input = input("\nMIK: ")` and exit words `["exit", "quit", "bye", "goodbye"]`.
- **Chat roles introduced:**
  - `user` — human prompt
  - `assistant` — AI reply
  - `system` — behavior instructions
- **Limitation:** Still **stateless**! Only the current `user_input` is sent, so the AI forgets your previous message immediately.

---

### Video 05 — Conversation History & Memory
- **Why LLMs forget:** Every API call is independent. Memory is just Python sending the full `messages` list on every request.
- **Fix:**
  ```python
  messages = []
  # inside loop:
  messages.append({"role": "user", "content": user_input})
  response = client.chat.completions.create(model=os.getenv("MODEL"), messages=messages)
  reply = response.choices[0].message.content
  messages.append({"role": "assistant", "content": reply})
  ```
- **Watch out for:** The **context window** (token limit). Very long histories eventually grow too big for the model.

---

### Video 06 — System Prompt & Personality
- **What changed:** Put a `system` message at index 0 of `messages`:
  ```python
  messages = [
      {"role": "system", "content": "You are a helpful and concise AI assistant. Reply clearly in 2-3 sentences."}
  ]
  ```
- **Why it matters:** Sets tone, persona, format, and rules **once** for the whole chat instead of repeating them in every user message.

---

### Video 07 — Tool Calling Basics
- **Why tools:** LLMs only predict text; they cannot read your system clock, files, or live APIs.
- **3 building blocks:**
  1. **Python function:** e.g. `get_current_time()`
  2. **JSON Schema (`TOOLS`):** tells the LLM the tool's `name`, `description`, and `parameters`
  3. **Function map (`FUNCTION_NAME_TO_FUNCTION_MAP`):** maps `"get_current_time"` → `get_current_time`
- **2-step flow:**
  1. **LLM Call #1** (with `tools=TOOLS`) → returns `msg.tool_calls`
  2. Append `msg`, run the Python function, append `{"role": "tool", "tool_call_id": tc.id, "content": str(result)}`
  3. **LLM Call #2** → LLM reads the tool result and replies in plain English
- **Remember:** Always save the assistant's `msg` (containing `tool_calls`) *before* appending the `role="tool"` result, and match `tool_call_id`.

---

### Video 08 — Tool Calling With Parameters
- **What changed:** Add parameters in the tool schema (`properties` + `required`), e.g. `city` for `get_weather(city)`.
- **Key lines:**
  ```python
  func_args = json.loads(tool_call.function.arguments or "{}")
  fn = FUNCTION_NAME_TO_FUNCTION_MAP[func_name]
  result = fn(**func_args)
  ```
- **Why `or "{}"`:** Protects `json.loads()` if a tool has no arguments or returns an empty string.
- **Limitation:** A single `if msg.tool_calls:` only supports **one** round of tool calls. If Tool B needs the output of Tool A, it breaks.

---

### Video 09 — Chained Tool Calling (The Agent Loop)
- **What changed:** Replace `if msg.tool_calls:` with a `while True:` **agent loop**:

```mermaid
sequenceDiagram
    participant U as User
    participant P as Python Agent Loop
    participant L as LLM
    participant T as Python Tools

    U->>P: "What is the weather at my location?"
    P->>L: messages + tools=TOOLS
    L-->>P: tool_calls: [get_current_location()]
    P->>T: get_current_location()
    T-->>P: "Delhi"
    P->>L: messages + assistant(tool_calls) + tool("Delhi")
    L-->>P: tool_calls: [get_weather(city="Delhi")]
    P->>T: get_weather("Delhi")
    T-->>P: "30°C, Sunny"
    P->>L: messages + assistant(tool_calls) + tool("30°C, Sunny")
    L-->>P: "It is 30°C and sunny in Delhi." (no tool_calls)
    P-->>U: Print final reply & break
```

- **Exit condition:** `if not msg.tool_calls:` → print answer, append assistant message, `break`.
- **Bonus:** Supports **single**, **parallel** (multiple independent tools in one step), **chained** (sequential dependency), and **hybrid** tool calls automatically.

---

### Video 10 — Debug Logging & Agent Polish
- **Toggleable debug logs:**
  ```python
  def log(*args):
      if os.getenv("DEBUG", "false").lower() == "true":
          print("\033[90m[log]", *args, "\033[0m")
  ```
- **ANSI colors:** Gray (`\033[90m`) for logs, green (`\033[92m`) for AI output, red (`\033[91m`) for errors, reset (`\033[0m`).
- **Infinite-loop safeguard:** Replace unbounded `while True:` with `for step in range(MAX_STEPS):` + an `else:` fallback message.
- **Edge cases handled:** `choice.finish_reason == "length"` and `msg.content or ""` (avoid crashing on `None`).

---

### Video 11 — Streaming Responses Word by Word
- **Why streaming:** Cuts perceived wait time — tokens appear immediately as generated.
- **Core pattern:**
  ```python
  stream = client.chat.completions.create(
      model=os.getenv("MODEL"),
      messages=messages,
      stream=True,
  )
  full_response = ""
  for chunk in stream:
      delta = chunk.choices[0].delta.content
      if delta:
          print(delta, end="", flush=True)
          full_response += delta
  messages.append({"role": "assistant", "content": full_response})
  ```
- **Must remember:** `flush=True` forces immediate terminal printing; still accumulate `full_response` to save in `messages`.

---

### Video 12 — Streaming AI Agent + Graceful `Ctrl+C`
- **Hard part solved:** When `stream=True` **and** `tools=TOOLS` are both enabled, tool calls arrive **split across multiple chunks** by `tc.index`.
- **Reassembly pattern:**
  ```python
  calls = {}  # index -> SimpleNamespace(id, function(name, arguments))
  for chunk in stream:
      if not chunk.choices:
          continue
      delta = chunk.choices[0].delta
      if delta.content:
          print(delta.content, end="", flush=True)
          full_text += delta.content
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
  ```
- **Loop decision:**
  - `if not calls:` → final text already streamed; save and `break`.
  - Else → execute `[calls[i] for i in sorted(calls)]`, append assistant `tool_calls` + `role="tool"` results, and loop.
- **Graceful `Ctrl+C`:** Wrap `input()` (exit cleanly) and the streaming/agent loop (print `[Interrupted]` and return to prompt) in `try ... except KeyboardInterrupt:`.

---

## 3. Master Cheat Sheet (30-Second Recall)

### The 4 Message Roles
| Role | Who writes it? | Key fields |
| --- | --- | --- |
| `system` | Developer | `role`, `content` |
| `user` | Human | `role`, `content` |
| `assistant` | LLM | `role`, `content` (and optional `tool_calls`) |
| `tool` | Your Python code | `role`, `tool_call_id`, `content` |

### Environment Variables (`.env`)
| Variable | Purpose |
| --- | --- |
| `BASE_URL` | Local Ollama OpenAI-compatible URL (`http://127.0.0.1:11434/v1`) |
| `API_KEY` / `OLLAMA_API_KEY` | API key (`"ollama"` locally; real key for cloud providers) |
| `MODEL` / `Model` | Model name (e.g. `qwen3:4b-instruct`) |
| `DEBUG` | Set `"true"` to show internal step/tool logs |

### Common Bugs & Fixes
1. **AI forgets previous message** → Forgot to append `user` and `assistant` to `messages`, or didn't pass `messages=messages`.
2. **Tool call error from API** → Forgot to append the assistant `msg` with `tool_calls` *before* appending `role="tool"`, or `tool_call_id` didn't match.
3. **`json.loads` crash** → Arguments string was empty; use `json.loads(tc.function.arguments or "{}")`.
4. **Chained tools stop early** → Used `if msg.tool_calls:` instead of a `while True:` / `for step in range(MAX_STEPS):` loop.
5. **Infinite tool loop** → Add `MAX_STEPS` cap.
6. **Stream prints nothing until end** → Forgot `flush=True` in `print(..., end="", flush=True)`.
7. **Streamed tool call crashes** → Forgot `if not chunk.choices: continue` or didn't reassemble `delta.tool_calls` by `tc.index`.
8. **`Ctrl+C` dumps ugly traceback** → Wrap `input()` and the agent loop in `try ... except KeyboardInterrupt:`.

---

## 4. What Comes Next in the Full Project

- **Main combined app in this repo:** [simple_ai_assistant.py](../simple_ai_assistant.py) + [tools.py](../tools.py) (uses real Open-Meteo weather API + `MAX_STEPS` + `DEBUG` logs).
- **Deep dive on tool calling:** [TOOL_CALLING_TUTORIAL.md](../TOOL_CALLING_TUTORIAL.md).
- **Streaming scratchpads:** [Stream_test.py](../Code_snippet/Stream_test.py) & [Stream_tool_test.py](../Code_snippet/Stream_tool_test.py).
