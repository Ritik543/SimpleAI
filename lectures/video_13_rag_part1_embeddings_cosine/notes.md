# Video 13 — Give Your AI Agent a Knowledge Base | RAG Part 1: Embeddings & Cosine Similarity

> **Source:** https://youtu.be/tBDI4RTmruY (*codestorywithMIK* — Advanced AI Playlist)
> **Code:** [embeddings_cosine_demo.py](embeddings_cosine_demo.py)

---

## Quick Key Points
- Base LLMs only know their training data — **RAG** connects them to my own private docs/notes.
- **Keyword search** matches exact letters (fails on synonyms like `"vacation"` vs `"annual leave"`).
- **Embeddings** turn text into a list of numbers (**vector**) that represents its **meaning**.
- **Pooling** combines token-level vectors inside the model into one single vector for the whole sentence.
- **Cosine similarity** compares the *angle* between two vectors (`-1` to `1`; closer to `1` = closer meaning).
- Local embedding model used with Ollama: **`nomic-embed-text`** (`ollama pull nomic-embed-text`).

---

## 1. Why Do We Need RAG?
- My AI agent (from Videos 01–12) can chat, remember history, call tools, and stream replies — **but** it still knows nothing about *my* private files, PDFs, or company policies.
- Retraining an LLM on new notes is slow and expensive.
- **RAG (Retrieval-Augmented Generation)** solves this cleanly:
  ```text
  User Question → Search MY docs for relevant pieces → Paste those pieces into the prompt → LLM answers!
  ```
- This video covers **Part 1** of RAG: how to search by *meaning* using **embeddings** and **cosine similarity**.

---

## 2. Keyword Search vs. Semantic Search

| Search Type | How it works | Example: Query = `"vacation days"` vs Doc = `"20 days annual leave"` |
| --- | --- | --- |
| **Keyword (Lexical)** | Checks exact string/word match | **FAILS** — `"vacation"` ≠ `"annual leave"` (0 shared words!) |
| **Semantic (Embeddings)** | Compares the *meaning* as numbers | **MATCHES** — both concepts sit close together in vector space |

---

## 3. Embeddings, Vectors, Dimensions & Pooling (Plain English)
- **Embedding:** Converting text (word, sentence, paragraph) into a list of floating-point numbers:
  ```text
  "vacation days"  → [0.021, -0.114, 0.389, ..., 0.042]   (768 numbers!)
  "annual leave"   → [0.019, -0.109, 0.371, ..., 0.051]   (very close numbers!)
  "office lunch"   → [-0.402, 0.215, -0.018, ..., 0.811]  (far away!)
  ```
- **Vector:** That list of numbers (think of it as coordinates/an arrow in space).
- **Dimensions:** How many numbers are in the vector (e.g., `nomic-embed-text` produces **768 dimensions**). Each dimension captures some subtle aspect of meaning.
- **Pooling:** Inside the model, every *token* gets its own vector. **Pooling** (e.g. mean pooling) averages/combines all those token vectors into **one single vector** representing the entire sentence or chunk.

### Calling Ollama Embeddings in Python
1. Pull the model once in your terminal:
   ```powershell
   ollama pull nomic-embed-text
   ```
2. Call the OpenAI-compatible embeddings endpoint:
   ```python
   response = client.embeddings.create(
       model="nomic-embed-text",
       input="How many vacation days do I get?",
   )
   vector = response.data[0].embedding
   ```

---

## 4. Cosine Similarity (Comparing Two Vectors)
- Instead of measuring straight-line distance (which gets thrown off by sentence length), we measure the **angle** between two vectors:

$$\text{cosine\_similarity}(A, B) = \frac{A \cdot B}{\|A\| \, \|B\|}$$

- **Score range (`-1` to `1`):**
  - **`1.0`** → same direction → identical meaning
  - **`0.0`** → perpendicular (90°) → unrelated
  - **`-1.0`** → opposite direction → opposite meaning
- **NumPy one-liner:**
  ```python
  np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
  ```
- In [embeddings_cosine_demo.py](embeddings_cosine_demo.py), we implement it with standard library `math.sqrt` so it runs without extra installs.

---

## 5. Run the Demo
```powershell
ollama pull nomic-embed-text
.\.simpleai\Scripts\python.exe lectures\video_13_rag_part1_embeddings_cosine\embeddings_cosine_demo.py
```

---

## 6. Real Experiment Findings (Important for Prep & Interviews!)

### My Actual Output
```text
Query: How many vacation days do I get?
Embedding dimensions: 768

Ranked results (highest cosine similarity first):
  [0.5893] Remote work is allowed up to two days per week with manager approval.
  [0.5835] Employees receive 20 days of paid annual leave per calendar year.
  [0.4031] Lunch is served in the office cafeteria between 12:30 PM and 2:00 PM.
  [0.3887] To reset your company laptop password, visit the IT self-service portal.
```

### What I Observed & Why It Happened
1. **Semantic grouping clearly worked:** Both HR-policy sentences scored way higher (`~0.58–0.59`) than unrelated docs (lunch `0.4031`, password reset `0.3887`).
2. **Why did "Remote work" (`0.5893`) slightly beat "Annual leave" (`0.5835`)?**
   - Only **`0.0058` apart** — practically a tie!
   - **Shared keyword & topic:** Both are HR policy sentences and both contain `"days"` (*"two **days** per week"* vs *"20 **days** of paid annual leave"*).
   - **Missing task prefixes for `nomic-embed-text`:** `nomic-embed-text` was trained specifically with asymmetric prefixes:
     - Query: `"search_query: " + query`
     - Document: `"search_document: " + doc`  
     Without those prefixes, query-to-document ranking can be slightly noisier.
3. **Key RAG takeaway (`top_k`, never just `top_1`):**
   - Never rely on only the single #1 similarity match!
   - Real RAG systems retrieve **`top_k`** chunks (e.g. top 2–3 or 5) and pass them all to the LLM — the LLM reads all of them and picks the exact answer (*"20 days of paid annual leave"*).
   - Optional next-level upgrade in production RAG: **reranking** (a cross-encoder/LLM re-scores the top-k chunks for precision) and **hybrid search** (keyword BM25 + semantic embeddings combined).

---

## 7. What Comes Next (RAG Part 2)
- Storing embeddings in a real **vector database** (e.g., ChromaDB) instead of re-embedding every time.
- **Chunking** long documents into smaller overlapping pieces.
- Connecting retrieval directly into the AI agent loop (Videos 09–12) as a knowledge-base tool!
