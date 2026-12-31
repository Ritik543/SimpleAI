# Video 14 — Make Your AI Agent Search Documents | RAG Part 2: Creating Embeddings & Searching

> **Source:** https://youtu.be/s1KC4CKx8Ww (*codestorywithMIK* — Advanced AI Playlist)
> **Transcript:** Verified directly from the full English YouTube transcript via `youtube-transcript-api`.
> **Code:** [doc_search.py](doc_search.py) | **Knowledge Base:** [knowledge_base/](knowledge_base/)

---

## Quick Key Points
- In this video we build our **first working document search** for RAG — **intentionally WITHOUT chunking** first, so we can *see* the problems that prove why chunking is needed!
- We create a `knowledge_base/` folder with **7 company `.txt` files** (company: *Zarvex Technologies*).
- **3-step pipeline:**
  1. `load_documents()` → read every `.txt` file into `[{"source": name, "text": content}, ...]`.
  2. `add_embeddings()` → compute 1 embedding per file and store it under `doc["vector"]`.
  3. `search()` → embed `user_query`, score every doc with **cosine similarity**, sort descending, return `[:top_k]`.
- Always use `with open(path, "r", encoding="utf-8") as f:` so files auto-close and special symbols (like `₹`) work identically on Windows, Mac, and Linux.
- **4 BIG limitations** discovered at the end → motivate **chunking**, **saving embeddings to disk/Vector DB**, and **similarity score thresholds**!

---

## 1. The Big Question: Why Not Just 1 Embedding Per File?
- In RAG, everyone says *"first split documents into chunks, then embed each chunk."*
- To avoid rote learning, Video 14 asks:
  > **"Why bother chunking? Why not just send the entire `.txt` file as 1 string to the embedding model?"**
- So we build **1 file = 1 embedding** first, run real searches, and then **discover the exact 4 problems** that force us to add chunking in the next video!

---

## 2. Step 1 — Building the Knowledge Base (`knowledge_base/`)
7 realistic `.txt` files for a sample company (*Zarvex Technologies*):
1. `hiring_process.txt` — 5 interview stages
2. `hr_docs.txt` — working hours, hybrid/remote work, reviews, notice period
3. `leave_policy.txt` — casual, earned, sick, **maternity**, and **paternity** leave
4. `medical_policy.txt` — insurance, annual limit, **maternity coverage** (uses `₹`!)
5. `rca_docs.txt` — Root Cause Analysis incident report
6. `tech_docs.txt` — API auth, rate limits, setup, logging
7. `travel_expenses.txt` — travel approval, hotel & meal limits (uses `₹`!)

*(Optional `.env` variable: `KB_FOLDER="knowledge_base"` alongside `EMBED_MODEL="nomic-embed-text"`.)*

---

## 3. Step 2 — Loading Documents (`load_documents`)
Each file becomes one dictionary inside the `documents` list:
```python
{
    "source": "leave_policy.txt",
    "text": "Leave Policy - Casual Leave\nEvery employee of Zarvex Technologies..."
}
```
- `sorted(os.listdir(folder))` → lists all files inside `folder` in clean alphabetical order.
- `if not name.endswith(".txt"): continue` → safety check to skip non-`.txt` files.
- `os.path.join(folder, name)` → safely combines folder + filename using the right slash for your OS (`\` on Windows, `/` on Mac/Linux).
- `f.read()` → reads the entire file into one big string (newlines show up as `\n`; blank lines show up as `\n\n`).

---

## 4. Step 3 — Adding Embeddings (`add_embeddings`)
- Loops through every dict in `documents`:
  ```python
  for doc in documents:
      doc["vector"] = get_embedding(doc["text"])
  ```
- Now each entry has **3 keys**:
  ```python
  {"source": "leave_policy.txt", "text": "...", "vector": [0.01, -0.04, ...]}  # 768 floats
  ```

---

## 5. Step 4 — Searching (`search`) & Sorting
1. Embed `user_query` using the **same embedding model** (`nomic-embed-text`).
2. Compute `cosine_similarity(query_vector, doc["vector"])` for all 7 docs.
3. Save `{"score": score, "source": doc["source"], "text": doc["text"], "size": len(doc["text"])}`.
4. Sort highest score first:
   ```python
   results.sort(key=lambda record: record["score"], reverse=True)
   return results[:top_k]
   ```
- In the video's test (`"How many days will I get for maternity leave?"`):
  - **`leave_policy.txt`** ranked #1 (contains exact maternity leave details!)
  - **`medical_policy.txt`** ranked #2 (`0.58` — because it mentions *maternity coverage*!)
  - **`travel_expenses.txt`** ranked #3 (`0.52`).

---

## 6. The 4 BIG Limitations (Interview Gold!)

| # | Problem in Video 14 | Why It Breaks at Scale | Action Item (Fix) |
| --- | --- | --- | --- |
| **1** | **1 file = 1 embedding** | A huge file with many topics gets squeezed into **one** 768-number vector → **"blurry" / inaccurate** representation! | **Chunking** — split each file into small focused chunks and embed each chunk. |
| **2** | **Reloading on every restart** | Calling `load_documents()` + `add_embeddings()` every time the agent starts is **slow & expensive** for thousands of files. | **Cache / Persist** embeddings to a JSON file or **Vector DB** (e.g. ChromaDB) and reload on startup. |
| **3** | **Sending the whole file to LLM** | A 14-line file is fine, but a huge policy PDF blows the **context window**, slows down replies, and **distracts small models** like `qwen3:4b`. | **Chunking** — send *only* the relevant chunk, not the entire document! |
| **4** | **Irrelevant queries still return `top_k`** | Asking *"Who is my best friend in my office?"* gives scores around `0.41–0.49`, yet our code **still** hands those docs to the LLM → confusion/hallucination! | **Score Threshold** — if the top score is below a cutoff (e.g. `< 0.50` / tuned threshold), return *"nothing relevant found in the knowledge base."* |

### My Real Experiment Proof (Whole-Document Problems Caught Live!)
```text
Embedded 7 documents.

User Query = How many days will I get for maternity leave?
  [0.70] leave_policy.txt (820 chars)
  [0.58] medical_policy.txt (664 chars)
  [0.54] travel_expenses.txt (602 chars)

User Query = Who is my best friend in my office?
  [0.49] hr_docs.txt (663 chars)
  [0.43] leave_policy.txt (820 chars)
  [0.41] travel_expenses.txt (602 chars)
```

**What this output proves about whole-document search:**
1. **Context bloat (even on tiny files!):** For maternity leave, `leave_policy.txt` (`0.70`) is the right file, **but** sending all **820 chars** sends casual leave, earned leave, sick leave, and portal instructions when we only needed ~2 sentences. On a real 50-page HR PDF, sending the whole file breaks the context window and confuses small LLMs.
2. **Blurry whole-file scores:** `travel_expenses.txt` (`0.54`) showed up in `top_3` for maternity leave just because it shares generic company-policy vocabulary!
3. **Dangerous score overlap on irrelevant queries:** *"Who is my best friend in my office?"* does **not** exist in any doc — yet `hr_docs.txt` still scored **`0.49`**, right next to `travel_expenses.txt` (`0.54`) from the *real* query (only a **`0.05` gap**!).
   - With whole-document embeddings, unrelated questions still look *"moderately similar"* (`0.41–0.49`), making it much harder to pick a clean cutoff threshold.
   - **Chunking** fixes both problems: each small chunk is about *one* topic, so relevant chunks jump higher while irrelevant chunks stay much lower!

---

## 7. Additional Beginner-Friendly Info (From Basics!)

> *Extra concepts explained simply so anyone who finished Videos 01–13 can follow every single line without confusion:*

### A. What Is `encoding="utf-8"`? (Computers Only Know Numbers!)
- Computers cannot store letters like `'a'` or `'₹'` directly — they only store **bytes** (numbers made of `0`s and `1`s).
- So Python needs a **rulebook** mapping each byte number → which character it represents.
- Without a rulebook, the byte for **`₹`** in `medical_policy.txt` might decode as `₹` on Windows but look like garbage (`â‚¹` or crash!) on Mac/Linux.
- **`UTF-8`** is the universal rulebook covering English, Hindi, symbols (`₹`), and emojis identically on **every** OS.

### B. What Is `with open(...) as f:`? (Context Manager)
- Opening a file borrows a resource from your OS. If you forget `f.close()`, your program can leak open files or fail to flush changes.
- Writing **`with open(path, "r", encoding="utf-8") as f:`** tells Python: *"when this indented block finishes — even if an error happens — automatically close `f`!"*
- `"r"` means **read-only mode** (won't accidentally edit or wipe the file).

### C. What Is a `lambda` Function?
- A tiny **1-line unnamed function** written inline when you don't want to write a full `def`.
- These two mean the **exact same thing**:
  ```python
  # Full function
  def get_score(record):
      return record["score"]
  results.sort(key=get_score, reverse=True)

  # Short lambda version
  results.sort(key=lambda record: record["score"], reverse=True)
  ```
- Read it in English as: *"given a `record`, sort using `record['score']`."*

### D. What Is List Slicing `results[:top_k]`?
- `my_list[start:stop]` grabs a slice starting at `start` up to (but **not including**) `stop`.
- Leaving `start` blank means `0`, so `results[:3]` returns indexes **`0, 1, 2`** (the top 3 items!).

### E. What Is `os.path.dirname(os.path.abspath(__file__))`?
- `__file__` is the path to the current Python script.
- `abspath(__file__)` turns it into the full path.
- `dirname(...)` grabs the folder containing that script.
- Using it lets `doc_search.py` always find `knowledge_base/` even if you run Python from a different working directory!

### F. Preview: JSON Cache vs. Vector Database
- **JSON file cache (simple starter):** Save `documents` (with vectors) to `kb_cache.json` using `json.dump()`. Fast to learn, great for tens/hundreds of chunks.
- **Vector Database (production, e.g. ChromaDB, FAISS, Qdrant):** Built specifically to store millions of vectors on disk and search them in milliseconds instead of looping with a Python `for` loop.

---

## 8. Run the Demo
```powershell
ollama pull nomic-embed-text
.\.simpleai\Scripts\python.exe lectures\video_14_rag_part2_doc_search\doc_search.py
```

---

## 9. What Comes Next (Video 15)
- **Chunking** (splitting large files into clean focused chunks, plus chunk overlap!)
- Persisting embeddings so we don't recompute them on every restart
- Handling irrelevant queries with a similarity threshold and wiring RAG right into our AI agent!
