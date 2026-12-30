# Video 13 — Give Your AI Agent a Knowledge Base | RAG Part 1: Embeddings & Cosine Similarity

> **Source:** https://youtu.be/tBDI4RTmruY (*codestorywithMIK* — Advanced AI Playlist)
> **Transcript:** Verified directly from the full English YouTube transcript via `youtube-transcript-api`.
> **Code:** [embeddings_cosine_demo.py](embeddings_cosine_demo.py)

---

## Quick Key Points
- So far (V01–V12), my agent only knows **2 sources**: (1) LLM training data and (2) tool calling outputs.
- Without RAG, asking about company docs (leave policy, medical policy, tech/RCA docs, hiring) makes the LLM say *"I don't know"* or **hallucinate confidently**.
- **Retraining** an LLM for company docs is too slow, costly, and infeasible — **RAG** pastes relevant retrieved context into the prompt instead.
- **Keyword (exact string) search** fails on synonyms (`"leaves"` vs `"days off"` vs `"vacation"` vs `"holiday"`); **semantic search** matches by *meaning* using **embeddings**.
- Local embedding model: **`nomic-embed-text:latest`** (274 MB, **768 dimensions**) via Ollama (`ollama pull nomic-embed-text`).
- **Pooling** combines every token's embedding into **one final vector** representing the whole sentence.
- **Cosine similarity** compares the **angle (direction)** between two vectors (`1` = same direction/similar, `0` = perpendicular/unrelated, `-1` = opposite/rare).
- **Golden rule (and limitation!):** Always embed the **query** and the **knowledge base** with the **EXACT same embedding model**. Changing models later means regenerating **all** stored embeddings.

---

## 1. Why Do We Need RAG?
- Up to Video 12, my agent has: chat loop, memory (`messages[]`), system prompt, tool calling, agent loop, debug mode, and streaming.
- **Problem:** If I want an **organizational/company agent**, it knows nothing about internal documents (leave policies, medical policies, tech docs, RCA/root-cause-analysis docs, hiring docs).
- **Bad solution:** Retrain `qwen3:4b` on company docs → way too slow, expensive, and hard to update.
- **RAG (Retrieval-Augmented Generation) solution:**
  ```text
  User Query → Find relevant context from MY knowledge base → Add context to prompt → LLM answers!
  ```
- Think of a **knowledge base** as all internal company documents stored together.

---

## 2. Keyword Search vs. Semantic Search
- Different words can mean the exact same thing:
  - *"How many sick leaves are allowed?"*
  - *"How many days off are available?"*
  - *"How many vacation days are allowed?"*
  - *"What is our company's holiday allowance?"*
- Exact string matching fails if the document says `"days off"` and the user asks `"vacation"`.
- **Semantic search** understands *meaning* using **embeddings**.

---

## 3. Embeddings, Dimensions & Pooling

### What Are Embeddings?
1. Text is split into **tokens** (not always whole words).
2. Each token gets a **token ID**.
3. Each token ID maps to an **embedding vector** (a list of numbers).
4. **Pooling** combines all token embeddings into **one final vector** for the whole text.

- **Similar meanings → similar numbers** (e.g., `"car"` `[0.82, 0.10, ...]` vs `"automobile"` `[0.79, 0.14, ...]` vs `"banana"` `[-0.12, 0.71, ...]`).
- We **cannot** manually label what index `0` or index `5` means (e.g., you can't say index 0 = `"has wheels"`). Embedding models learn all dimensions automatically during training.

### Chat Model vs. Embedding Model Naming Convention
| Model | Family | Generation / Task | Type / Size | Purpose |
| --- | --- | --- | --- | --- |
| `qwen3:4b` | `qwen` | gen `3` | `4b` params | **Chatting** (generates text) |
| `nomic-embed-text:latest` | `nomic` | `embed` (task) | `text` (274 MB, **768 dims**) | **Searching** (generates embeddings) |

*(There are also image embedding models for images — we use `text` for simplicity.)*

### Calling Ollama Embeddings in Python
1. Start Ollama (`ollama serve`) and pull the model:
   ```powershell
   ollama pull nomic-embed-text
   ```
2. Add `EMBED_MODEL="nomic-embed-text"` to `.env`, then call:
   ```python
   # Single string input
   response = client.embeddings.create(model=os.getenv("EMBED_MODEL"), input="I am a good person.")
   vector = response.data[0].embedding  # length = 768

   # Batch input (multiple strings at once!)
   response = client.embeddings.create(
       model=os.getenv("EMBED_MODEL"),
       input=["I am a good boy.", "Python is a good language.", "He is a good coder."],
   )
   for i, item in enumerate(response.data):
       print(i, len(item.embedding), item.embedding[:5])  # all length 768
   ```

---

## 4. Cosine Similarity & NumPy

### Intuition (2D Example from the Lecture)
- Vectors `(1, 0)` (length **1**) and `(2, 0)` (length **2**) have *different lengths*, **but** both arrows point in the **same direction** → cosine similarity = **`1.0`**!
- Vector `(0, 1)` is **perpendicular (90°)** to `(1, 0)` → dot product = `0` → cosine similarity = **`0.0`** (unrelated).
- Opposite direction → negative (very rare in practice).

### Formula
$$\text{cosine\_similarity}(A, B) = \frac{A \cdot B}{\|A\| \, \|B\|}$$

- **Dot product:** multiply matching elements and sum them up.
- **Length (norm):** square root of sum of squares (Pythagorean theorem).
- **NumPy (Numerical Python, est. 2005):** `pip install numpy`
  ```python
  import numpy as np

  def cosine_similarity(a, b):
      return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
  ```
- **Threshold note:** Values close to `1` = similar; around `0` = unrelated. Exact thresholds vary by model.

### Instructor's Demo Result (`semantic_search_test.py`)
- Text 1: `"Python is a programming language."`
- Text 2: `"Python is used to write AI-related code snippets."` → **`0.70`** (similar!)
- Text 3: `"I love eating apples every morning."` → **`0.33`** (unrelated!)
- Formatting tip: `:.2f` rounds to 2 decimal places; `:.4f` rounds to 4 decimal places.

---

## 5. Golden Rule & Limitation (Exam / Interview!)
> **The embedding model used for the user query MUST be the exact same model used to embed the knowledge base.**
- If you later switch from `Model 1` to `Model 2` for queries, **all** stored knowledge-base embeddings become useless — you must **regenerate every single embedding** with `Model 2`.

---

## 6. My Real Experiment Findings (`embeddings_cosine_demo.py`)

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
1. **Semantic grouping worked:** Both HR-policy sentences scored way higher (`~0.58–0.59`) than unrelated docs (lunch `0.4031`, password reset `0.3887`).
2. **Why "Remote work" (`0.5893`) slightly beat "Annual leave" (`0.5835`):**
   - Only **`0.0058` apart** — practically a tie!
   - Both are HR policies and both contain `"days"` (*"two **days** per week"* vs *"20 **days** of paid annual leave"*).
   - `nomic-embed-text` prefers task prefixes: `"search_query: "` for questions and `"search_document: "` for stored docs.
3. **Key RAG takeaway:** Retrieve **`top_k`** chunks (e.g. top 2–5), never just `top_1`, and let the LLM pick the exact answer. Production RAG often adds **reranking** and **hybrid search** (keyword BM25 + semantic embeddings).

---

## 7. Run the Demo
```powershell
ollama pull nomic-embed-text
.\.simpleai\Scripts\python.exe lectures\video_13_rag_part1_embeddings_cosine\embeddings_cosine_demo.py
```

---

## 8. What Comes Next (Video 14 — RAG Part 2)
- Build the full RAG pipeline from scratch and connect it directly into our AI agent!
