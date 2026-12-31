# Video 15 — Chunking & Local Vector Store | RAG Part 3 (Fixing Naive RAG)

> **Source:** https://youtu.be/FNZvyn1Sh_4 (*codestorywithMIK* — Advanced AI Playlist)
> **Transcript:** Verified directly from the full English YouTube transcript via `youtube-transcript-api`.
> **Code:** [chunk_search.py](chunk_search.py) | **Reused KB:** [Video 14 `knowledge_base/`](../video_14_rag_part2_doc_search/knowledge_base/)

---

## Quick Key Points
- Video 14 built a **naive RAG** (1 file = 1 embedding) so we could *feel* the problems. Video 15 fixes **two huge ones**:
  1. **Chunking:** split every file into small, focused sections instead of embedding whole files.
  2. **Local persistence (`vector_store.json`):** save embedded chunks to disk so restarts load **instantly** instead of re-embedding every time!
- **Definition of a chunk:** *"A small piece of a document focused enough to match a query and complete enough to be understood on its own."*
- **Strategy used here:** **1 section = 1 chunk** (split on `"\n\n"`, clean with `.strip()`, skip empty parts).
- **Each chunk dict holds 4 fields:** `source`, `chunk_id`, `text`, and `vector`.
- **Save / Load:** `json.dump(chunks, f, indent=4)` (write) and `json.load(f)` (read), guarded by `os.path.exists(VECTOR_STORE_FILE)`.
- **3 new limitations discovered** at the end: stale `vector_store.json` when docs change, embedding model/dimension mismatch (`768` vs `1024`), and calling the API 1 chunk at a time instead of **batching**.

---

## 1. Why Chunking Is Essential (The Multi-File Example)
Suppose a user asks:
> **"How many days of leave can I take if I am hospitalized, and what costs are covered?"**

That **one question** has **two hidden questions**:
1. *Leave days* → lives in `leave_policy.txt`
2. *Hospitalization costs* → lives in `medical_policy.txt`

- With Video 14 (`doc_search.py`), sending **both entire files** wastes tons of tokens, risks hitting the context window, and feeds unrelated policies to the LLM (causing distraction/hallucination on small models like `qwen3:4b`).
- With **chunking**, we pull just the **exact 2 small chunks**:
  - `leave_policy.txt` → sick/hospitalization leave chunk
  - `medical_policy.txt` → hospitalization coverage chunk
  → Tiny, crisp, focused context — **even `top_k = 3` is super lightweight!**

---

## 2. How Big Should a Chunk Be? (Strategies)
- **No single universal standard** — it depends on your documents and search goal.
- **Common rule of thumb:** **512–1024 tokens** (~200–800 words).
- **Our tutorial strategy:** **1 section = 1 chunk**, splitting wherever a blank line (`"\n\n"`) separates two sections.
- **Real-world strategies you'll hear in interviews:**
  - **Recursive splitting:** Try splitting by headings → if still too big, split by paragraphs → then sentences → then words, until each piece fits the size limit.
  - **Chunk overlap:** Repeat the last ~10–20% of Chunk 0 at the start of Chunk 1 so sentences spanning a boundary don't lose meaning!

```text
Without overlap:  [ ...sentence starts in C0 | finishes in C1... ]   <- context split!
With overlap:     [ ...sentence starts in C0 ]
                                   [ starts in C0 | finishes in C1 ] <- context preserved!
```

---

## 3. Data Shape Evolution (Video 14 → Video 15)

**Before (Video 14 — whole file):**
```python
{"source": "leave_policy.txt", "text": "<ENTIRE FILE>", "vector": [...]}
```

**After (Video 15 — focused chunks):**
```python
{"source": "leave_policy.txt", "chunk_id": 3, "text": "Leave Policy - Maternity...", "vector": [...]}
```
Now every search result tells us the exact **filename**, **chunk number**, **text snippet**, and **similarity score**!

---

## 4. Local Vector Store (`vector_store.json`)

- **Problem:** Every time we re-ran `chunk_search.py`, Python reloaded all files, re-chunked them, and re-called Ollama to embed every single chunk!
- **Fix:** Save the finished `chunks` list to **`vector_store.json`**:
  - **1st run:** `os.path.exists(VECTOR_STORE_FILE)` is `False` → create chunks → embed → `save_vector_store(chunks)` with `json.dump(chunks, f, indent=4)`.
  - **2nd+ runs:** `os.path.exists(VECTOR_STORE_FILE)` is `True` → `load_vector_store()` with `json.load(f)` → **instant startup!**
- *(Optional `.env` variable from tutorial: `VECTOR_STORE_FILE="knowledge_base/vector_store.json"`.)*
- In production, a real **Vector Database** (ChromaDB, Qdrant, FAISS, Pinecone) replaces this local JSON file to handle millions of vectors fast.

---

## 5. Video 15's Test Query Result
Query: **`"What are the benefits of maternity leaves?"`**
- Top matches come back **tiny and focused** from **both** files:
  1. `leave_policy.txt` → Maternity & Paternity Leave chunk
  2. `medical_policy.txt` → Maternity Coverage chunk
  3. `leave_policy.txt` → Earned Leave chunk (lower match because it mentions `"leave"`)
- Notice how much cleaner and smaller the context is compared to sending whole files!

---

## 6. The 3 Remaining Limitations (Prep & Interview Gold!)

| # | Limitation | Why It Matters | Fix |
| --- | --- | --- | --- |
| **1** | **Stale `vector_store.json`** | If someone edits or adds a `.txt` file in `knowledge_base/`, the saved JSON still contains the **old** chunks. | Re-index on file changes (e.g. compare file hash or modified timestamp). |
| **2** | **Model / Dimension Mismatch** | `nomic-embed-text` outputs **768 dims**; `mxbai-embed-large` outputs **1024 dims**. Mixing vectors from two models breaks search! | Store `"embed_model": EMBED_MODEL` inside `vector_store.json`; warn or re-embed automatically if the model changes. |
| **3** | **1 Chunk = 1 API Call** | Calling `client.embeddings.create` once per chunk makes ~30–40 separate HTTP round trips (slow!). | **Batching:** send 10 chunks per call (e.g. 40 chunks = just **4 calls**!). OpenAI even allows up to **2,048 strings** per call. |

---

## 7. Additional Beginner-Friendly Info (From Basics!)

> *Extra Python & AI concepts explained simply so anyone who finished Videos 01–14 understands everything:*

### A. `"\n"` vs `"\n\n"` and `.strip()`
- `\n` is the invisible **Enter / newline** character at the end of a line.
- A **blank line** between two paragraphs is two Enters in a row: **`\n\n`**.
- So `text.split("\n\n")` neatly breaks a document into **sections**!
- `.strip()` removes extra spaces, tabs, and newlines from the **start and end** of a string (`"  hello\n".strip()` → `"hello"`).

### B. `list.append()` vs `list.extend()` (Very Common Bug!)
```python
a = [1, 2]
b = [3, 4]

a.append(b)  # -> [1, 2, [3, 4]]   (nested list! WRONG for chunks!)
a.extend(b)  # -> [1, 2, 3, 4]     (flat list! RIGHT for chunks!)
```
That's why `create_chunks()` uses **`chunks.extend(chunk_document(doc))`**.

### C. `json.dump()` vs `json.load()` (File I/O)
- **`json.dump(data, f, indent=4)`** → writes Python lists/dicts **into** a file as JSON text (`indent=4` adds nice spacing so humans can read it).
- **`json.load(f)`** → reads JSON text **from** a file back into Python lists/dicts.
- Easy memory trick: **d**ump = to **d**isk; **l**oad = into **l**ive Python memory.

### D. `os.path.exists(path)`
- Returns `True` if a file/folder already exists at `path`, otherwise `False`.
- Used here as a simple **cache check** before doing slow embedding work.

### E. What Is Batching & Why Are HTTP Round Trips Slow?
- Every `client.embeddings.create(...)` call sends a network request to Ollama/OpenAI and waits for a reply (**1 HTTP round trip**).
- Sending **1 chunk at a time** = 40 round trips.
- Sending **10 chunks in one list** (`input=[c1, c2, ..., c10]`) = **4 round trips** → much faster with less overhead!

---

## 8. Run the Demo
```powershell
ollama pull nomic-embed-text

# 1st run: creates chunks, embeds them, saves vector_store.json
.\.simpleai\Scripts\python.exe lectures\video_15_rag_part3_chunking_vector_store\chunk_search.py

# 2nd run: loads INSTANTLY from vector_store.json!
.\.simpleai\Scripts\python.exe lectures\video_15_rag_part3_chunking_vector_store\chunk_search.py
```

---

## 9. What Comes Next (Video 16)
- Handling stale vector stores / model checks / batching / similarity thresholds
- Plugging this chunk retriever directly into our AI agent loop (Videos 09–12) so the LLM actually answers company questions using our knowledge base!
